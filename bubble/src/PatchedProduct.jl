"""
Patched element-wise product of two quantics tensor trains (Sec. 5.2 and App. E of the paper), and the monolithic
product with the same kernels.

A tensor train is a `Vector{Array{ComplexF64,3}}` of cores (χ_left, 2, χ_right); site 1 is the most significant digit.
Truncation tolerances are absolute squared Frobenius budgets, spread evenly over the cuts of a sweep.

- `patch_inputs`: adaptive patching of both factors (SVD variant). The budget of a train is (τ ‖train‖)²; a node of
  the patch tree at depth k gets the share 2^-k of it. A node is rounded with a tenth of its share; if the rounded bond
  dimension is within the cap χ_p, the rest of the share rounds it into a patch, otherwise it is cut in two along the
  next site of the split order.
- `patched_product`: every compatible pair multiplied by the zip-up algorithm and rounded, then all products merged
  back into one train by `merge_patches`.
- `mono_product`: the unpatched product: both inputs rounded once, zip-up, output rounded.

Canonical forms are kept along the way, so each rounding is a single SVD sweep.
"""
module PatchedProduct

using LinearAlgebra

export TT, Patch, maxbond, ttnorm, sweep_rl!, patch_inputs, refine_common, zipup, patched_product, merge_patches,
       mono_product

const TT = Vector{Array{ComplexF64,3}}

struct Patch
    prefix::Vector{Int}   # the digits fixed so far, in split order (0-based)
    tt::TT                # the train on the remaining sites
end

maxbond(tt) = maximum((max(size(c, 1), size(c, 3)) for c in tt); init = 1)
ttcopy(tt) = TT([copy(c) for c in tt])

# canonical forms and rounding

"QR sweep: every core but the last becomes left-orthogonal."
function leftorth!(tt)
    for i in 1:length(tt)-1
        χl, d, χr = size(tt[i])
        F = qr(reshape(tt[i], χl * d, χr))
        Q = Matrix(F.Q)
        k = size(Q, 2)
        tt[i] = reshape(Q, χl, d, k)
        R = F.R[1:k, :]
        χl2, d2, χr2 = size(tt[i+1])
        tt[i+1] = reshape(R * reshape(tt[i+1], χl2, d2 * χr2), k, d2, χr2)
    end
    return tt
end

"LQ sweep: every core but the first becomes right-orthogonal."
function rightorth!(tt)
    for i in length(tt):-1:2
        χl, d, χr = size(tt[i])
        F = qr(transpose(reshape(tt[i], χl, d * χr)))   # A' = QR  ->  A = R' Q'
        Q = Matrix(F.Q)
        k = size(Q, 2)
        tt[i] = reshape(transpose(Q), k, d, χr)
        L = transpose(F.R[1:k, :])
        χl2, d2, χr2 = size(tt[i-1])
        tt[i-1] = reshape(reshape(tt[i-1], χl2 * d2, χr2) * L, χl2, d2, k)
    end
    return tt
end

ttnorm(tt) = norm(rightorth!(ttcopy(tt))[1])

"SVD by divide and conquer (LAPACK gesdd), falling back to QR iteration (gesvd) when gesdd does not converge."
function robust_svd(M)
    try
        return svd(M)
    catch e
        e isa LinearAlgebra.LAPACKException || rethrow()
        return svd(M; alg = LinearAlgebra.QRIteration())
    end
end

"Number of values to keep so that the discarded squared tail of `S` (descending) is at most `disc2`."
function keepcount(S, disc2)
    k = length(S)
    tail = 0.0
    while k > 1 && tail + S[k]^2 <= disc2
        tail += S[k]^2
        k -= 1
    end
    return k
end

"""
Left-to-right truncation sweep of a right-canonical train, `per` discarded per cut; in place, result left-canonical.
The singular values of every cut are appended to `spectra` if given.
"""
function sweep_lr!(c, per; spectra = nothing)
    for i in 1:length(c)-1
        χl, d, χr = size(c[i])
        F = robust_svd(reshape(c[i], χl * d, χr))
        spectra === nothing || push!(spectra, F.S)
        k = keepcount(F.S, per)
        c[i] = reshape(F.U[:, 1:k], χl, d, k)
        R = F.S[1:k] .* F.Vt[1:k, :]
        χl2, d2, χr2 = size(c[i+1])
        c[i+1] = reshape(R * reshape(c[i+1], χl2, d2 * χr2), size(R, 1), d2, χr2)
    end
    return c
end

"Right-to-left truncation sweep of a left-canonical train, `per` discarded per cut; in place, result right-canonical."
function sweep_rl!(c, per)
    for i in length(c):-1:2
        χl, d, χr = size(c[i])
        F = robust_svd(reshape(c[i], χl, d * χr))
        k = keepcount(F.S, per)
        c[i] = reshape(F.Vt[1:k, :], k, d, χr)
        US = F.U[:, 1:k] .* transpose(F.S[1:k])
        χl2, d2, _ = size(c[i-1])
        c[i-1] = reshape(reshape(c[i-1], χl2 * d2, χl) * US, χl2, d2, size(US, 2))
    end
    return c
end

"Rounded copy: right-orthogonalize, then one left-to-right sweep with total discarded weight at most `abstol2`."
function ttround(tt; abstol2)
    c = rightorth!(ttcopy(tt))
    return sweep_lr!(c, length(c) > 1 ? abstol2 / (length(c) - 1) : 0.0)
end

"Exact sum of two trains of equal length (block-diagonal cores)."
function ttadd(a, b)
    L = length(a)
    out = TT(undef, L)
    for i in 1:L
        al, d, ar = size(a[i])
        bl, _, br = size(b[i])
        if L == 1
            out[i] = a[i] .+ b[i]
        elseif i == 1
            c = zeros(ComplexF64, 1, d, ar + br)
            c[:, :, 1:ar] = a[i]
            c[:, :, ar+1:end] = b[i]
            out[i] = c
        elseif i == L
            c = zeros(ComplexF64, al + bl, d, 1)
            c[1:al, :, :] = a[i]
            c[al+1:end, :, :] = b[i]
            out[i] = c
        else
            c = zeros(ComplexF64, al + bl, d, ar + br)
            c[1:al, :, 1:ar] = a[i]
            c[al+1:end, :, ar+1:end] = b[i]
            out[i] = c
        end
    end
    return out
end

# patching

"""
The child of a right-canonical train with the digit at position `p` fixed to `s` (right-canonical), or nothing if it
is zero: the core slice is contracted into the left neighbour, then LQ steps from there down to the second core
restore the canonical form.
"""
function restrict_at(c, p, s)
    if p == 1
        v = c[1][:, s+1, :]
        norm(v) == 0 && return nothing
        χ1, d, χ2 = size(c[2])
        return TT(vcat([reshape(v * reshape(c[2], χ1, d * χ2), 1, d, χ2)], c[3:end]))
    end
    M = c[p][:, s+1, :]
    iszero(M) && return nothing
    χl, d, _ = size(c[p-1])
    child = TT(vcat(c[1:p-2], [reshape(reshape(c[p-1], χl * d, :) * M, χl, d, size(M, 2))], c[p+1:end]))
    for i in p-1:-1:2
        χl, d, χr = size(child[i])
        F = qr(transpose(reshape(child[i], χl, d * χr)))
        Qm = Matrix(F.Q)
        k = size(Qm, 2)
        child[i] = reshape(transpose(Qm), k, d, χr)
        Lm = transpose(F.R[1:k, :])
        χl2, d2, _ = size(child[i-1])
        child[i-1] = reshape(reshape(child[i-1], χl2 * d2, χl) * Lm, χl2, d2, k)
    end
    norm(child[1]) == 0 && return nothing
    return child
end

"""
Position of the split site within the remaining sites, per depth: `pos[k+1]` is where the digit fixed at depth k + 1
sits in a train whose first k digits (in `order`) are fixed.
"""
function split_positions(order)
    pos = Int[]
    remaining = collect(1:length(order))
    for k in 1:length(order)-1
        p = findfirst(==(order[k]), remaining)
        push!(pos, p)
        deleteat!(remaining, p)
    end
    return pos
end

"Largest bond a second rounding with `disc2` discarded per cut would keep, from the spectra of the first."
bond_estimate(spectra, disc2) = maximum((keepcount(S, disc2) for S in spectra); init = 1)

# A node is cut without forming its patch when the bond estimated from its first rounding exceeds the cap by this
# factor (the patch would not fit either).
const SPLIT_MARGIN = 1.2
# The fraction of its share with which a node is rounded before it decides; a patch uses the rest.
const PARENT_FRAC = 0.1
# a node of the patch tree: the digits fixed so far and the train on the remaining sites
const Node = Tuple{Vector{Int},TT}

"""
One node of the patch tree (a right-canonical train with digits `prefix` fixed): returns `(patch, children)`, one of
them empty.
"""
function process_node(prefix, tt, abstol2, cap, pos)
    c = TT(copy(tt))
    L = length(c)
    share = abstol2 / 2.0^length(prefix)
    nb = max(L - 1, 1)
    spec = Vector{Float64}[]
    sweep_lr!(c, PARENT_FRAC * share / nb; spectra = spec)    # left-canonical
    leaf = L <= 1
    if leaf || bond_estimate(spec, (1 - PARENT_FRAC) * share / nb) <= SPLIT_MARGIN * cap
        cand = sweep_rl!(TT(copy(c)), (1 - PARENT_FRAC) * share / nb)    # right-canonical
        if maxbond(cand) <= cap || leaf
            return Patch(copy(prefix), cand), Node[]
        end
    end
    rightorth!(c)
    kids = Node[]
    for s in 0:1
        child = restrict_at(c, pos[length(prefix)+1], s)
        child === nothing || push!(kids, (vcat(prefix, s), child))
    end
    return nothing, kids
end

"Adaptive patching of one train, level by level; the patches are right-canonical."
function patch_train(tt; cap, reltol, pos)
    root = rightorth!(ttcopy(tt))
    abstol2 = (reltol * norm(root[1]))^2
    patches = Patch[]
    frontier = Node[(Int[], root)]
    while !isempty(frontier)
        next = Node[]
        for (prefix, t) in frontier
            p, kids = process_node(prefix, t, abstol2, cap, pos)
            p === nothing ? append!(next, kids) : push!(patches, p)
        end
        frontier = next
    end
    return patches
end

"""
    patch_inputs(A, B; cap, reltol, split_order)

Patches of both trains with bond cap `cap` and relative tolerance `reltol`, the digits fixed in `split_order` (sites).
Returns `(patches of A, patches of B, pos)`, `pos` the split positions for `refine_common` and `merge_patches`.
"""
function patch_inputs(A, B; cap, reltol, split_order)
    pos = split_positions(collect(split_order))
    return patch_train(A; cap, reltol, pos), patch_train(B; cap, reltol, pos), pos
end

"A patch with `length(from)` digits fixed, restricted further to the digits `to[length(from)+1:end]`."
function deepen(tt, from, to, pos)
    for k in length(from)+1:length(to)
        tt = restrict_at(tt, pos[k], to[k])
        tt === nothing && return nothing
    end
    return tt
end

"""
The compatible pairs `(prefix, a, b)` on the common refinement of two patch sets; the coarser patch is restricted to
the finer one's domain (it stays right-canonical), not rounded.
"""
function refine_common(pa, pb, pos)
    isprefix(p, q) = length(p) <= length(q) && q[1:length(p)] == p
    pairs = Tuple{Vector{Int},TT,TT}[]
    for a in pa, b in pb
        if isprefix(a.prefix, b.prefix)
            ta = deepen(a.tt, a.prefix, b.prefix, pos)
            ta === nothing || push!(pairs, (b.prefix, ta, b.tt))
        elseif isprefix(b.prefix, a.prefix)
            tb = deepen(b.tt, b.prefix, a.prefix, pos)
            tb === nothing || push!(pairs, (a.prefix, a.tt, tb))
        end
    end
    return pairs
end

# products

"""
    zipup(a, b; abscut2)

Element-wise product of two right-canonical trains by zip-up: each local unfolding is factorized by LQ and its small
factor truncated by SVD to discarded weight `abscut2`. The output is left-canonical.
"""
function zipup(a, b; abscut2)
    L = length(a)
    out = TT(undef, L)
    C = ones(ComplexF64, 1, 1, 1)
    for i in 1:L
        χc, χa, χb = size(C)
        ai, bi = a[i], b[i]
        _, d, χa2 = size(ai)
        _, _, χb2 = size(bi)
        T2 = reshape(reshape(C, χc * χa, χb) * reshape(bi, χb, d * χb2), χc, χa, d, χb2)
        T = Array{ComplexF64}(undef, χc, d, χa2, χb2)
        for βp in 1:χb2, s in 1:d
            mul!(view(T, :, s, :, βp), view(T2, :, :, s, βp), view(ai, :, s, :))
        end
        if i == L
            out[i] = reshape(T, χc, d, 1)
            break
        end
        M = reshape(T, χc * d, χa2 * χb2)
        m, n = size(M)
        if m <= n
            _, τq = LAPACK.gelqf!(M)
            Lm = tril!(M[:, 1:m])
            LAPACK.orglq!(M, τq)
            F = robust_svd(Lm)
        else
            F = robust_svd(M)
        end
        k = keepcount(F.S, abscut2)
        out[i] = reshape(F.U[:, 1:k], χc, d, k)
        Ct = m <= n ? (F.S[1:k] .* F.Vt[1:k, :]) * M : F.S[1:k] .* F.Vt[1:k, :]
        C = reshape(Ct, k, χa2, χb2)
    end
    return out
end

"Norm of a left-canonical train: the norm of its last core."
lcnorm(tt) = norm(tt[end])

"""
    patched_product(PA, PB, pos; τ, normX)

Product of two patch sets: the zip-up of every compatible pair (cut τ²‖X‖² 2^-k / L per site for a pair at depth k,
‖X‖ = `normX`), each product rounded with its share of the budget τ²‖X̃‖² (X̃ the sum of the products), then merged.
Returns `(X, stats)`.
"""
function patched_product(PA, PB, pos; τ, normX)
    t0 = time()
    pairs = refine_common(PA, PB, pos)
    raw = map(pairs) do (prefix, ta, tb)
        Patch(prefix, zipup(ta, tb; abscut2 = τ^2 * normX^2 * 2.0^-length(prefix) / length(ta)))
    end
    budget = τ^2 * sum(lcnorm(p.tt)^2 for p in raw)
    out = [Patch(p.prefix, sweep_rl!(p.tt, budget / 2.0^length(p.prefix) / max(length(p.tt) - 1, 1))) for p in raw]
    tprod = time() - t0
    t1 = time()
    X = merge_patches(out; abstol2 = budget, pos)
    return X, (; product = tprod, merge = time() - t1, npairs = length(pairs))
end

"""
    merge_patches(patches; abstol2, pos)

Binary merge tree: siblings (the same prefix except the last digit) are lifted one level up (a one-hot core for their
digit inserted at its position, `pos`), summed and rounded, until one full-length train remains. The budget `abstol2`
is split evenly over the levels and, within a level, over the merged sums.
"""
function merge_patches(patches; abstol2, pos)
    current = Dict{Vector{Int},TT}(p.prefix => p.tt for p in patches)
    depthmax = maximum(length(p.prefix) for p in patches)
    per = abstol2 / max(depthmax, 1)
    for depth in depthmax:-1:1
        parents = unique([k[1:end-1] for k in keys(current) if length(k) == depth])
        nparents = max(length(parents), 1)
        p = pos[depth]
        for par in parents
            acc = nothing
            for s in 0:1
                k = vcat(par, s)
                haskey(current, k) || continue
                tt = current[k]
                χ = p == 1 ? 1 : size(tt[p-1], 3)
                E = zeros(ComplexF64, χ, 2, χ)
                for a in 1:χ
                    E[a, s+1, a] = 1
                end
                lifted = TT(vcat(tt[1:p-1], [E], tt[p:end]))
                acc = acc === nothing ? lifted : ttadd(acc, lifted)
                delete!(current, k)
            end
            current[par] = ttround(acc; abstol2 = per / nparents)
        end
    end
    return current[Int[]]
end

"""
    mono_product(A, B; τ, normX)

The unpatched product with the kernels of the patched one: each input rounded once (a QR sweep, then a right-to-left
sweep with the budget (τ‖·‖)²), the zip-up (cut τ²‖X‖²/L per site) and the output rounded with τ²‖X̃‖².
Returns `(X, stats)`.
"""
function mono_product(A, B; τ, normX)
    t0 = time()
    ins = map((A, B)) do T
        c = leftorth!(ttcopy(T))
        sweep_rl!(c, (τ * norm(c[end]))^2 / max(length(c) - 1, 1))
    end
    tround = time() - t0
    t1 = time()
    X = zipup(ins[1], ins[2]; abscut2 = τ^2 * normX^2 / length(A))
    tprod = time() - t1
    t2 = time()
    sweep_rl!(X, τ^2 * lcnorm(X)^2 / max(length(X) - 1, 1))
    return X, (; round = tround, product = tprod, output = time() - t2, time = time() - t0,
               bond_in = (maxbond(ins[1]), maxbond(ins[2])))
end

end # module
