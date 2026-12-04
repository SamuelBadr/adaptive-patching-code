# Shared by the Julia scripts: the vertices of vertices.h5 as tensor trains (cores (χl, 8, χr), site 1 the most
# significant bits, local index s = b_ω + 2 b_ν + 4 b_ν'), their rounding, and the patching rule of the BSE driver
# (src/patching.rs).
using HDF5, LinearAlgebra

const TT = Vector{Array{ComplexF64,3}}

"The train `name` (Gamma, F or Phi) of an open vertices.h5."
function read_train(f, name)
    g = f[name]["cores"]
    TT([begin
            h = g[lpad(j, 3, '0')]
            reshape(read(h["data_re"]) .+ 1im .* read(h["data_im"]), Tuple(read(h["shape"])))
        end for j in 0:read(g["count"])-1])
end

maxbond(tt) = maximum((max(size(c, 1), size(c, 3)) for c in tt); init = 1)

"LQ sweep: every core but the first becomes right-orthogonal."
function rightorth!(tt)
    for i in length(tt):-1:2
        χl, d, χr = size(tt[i])
        F = qr(transpose(reshape(tt[i], χl, d * χr)))
        Q = Matrix(F.Q)
        k = size(Q, 2)
        tt[i] = reshape(transpose(Q), k, d, χr)
        L = transpose(F.R[1:k, :])
        χl2, d2, χr2 = size(tt[i-1])
        tt[i-1] = reshape(reshape(tt[i-1], χl2 * d2, χr2) * L, χl2, d2, k)
    end
    return tt
end

ttnorm(tt) = norm(rightorth!(TT([copy(c) for c in tt]))[1])

"SVD by divide and conquer (LAPACK gesdd), falling back to QR iteration (gesvd) when gesdd does not converge."
function robust_svd(M)
    try
        return svd(M)
    catch e
        e isa LinearAlgebra.LAPACKException || rethrow()
        return svd(M; alg = LinearAlgebra.QRIteration())
    end
end

"""
Rounded copy: right-orthogonalize, then one left-to-right sweep of truncated SVDs. The discarded squared weight is at
most `abstol2` (or `(reltol ‖tt‖)²`), spread evenly over the cuts.
"""
function ttround(tt; abstol2 = 0.0, reltol = nothing)
    c = rightorth!(TT([copy(x) for x in tt]))
    L = length(c)
    reltol === nothing || (abstol2 = (reltol * norm(c[1]))^2)
    per = L > 1 ? abstol2 / (L - 1) : 0.0
    for i in 1:L-1
        χl, d, χr = size(c[i])
        F = robust_svd(reshape(c[i], χl * d, χr))
        k = length(F.S)
        tail = 0.0
        while k > 1 && tail + F.S[k]^2 <= per
            tail += F.S[k]^2
            k -= 1
        end
        c[i] = reshape(F.U[:, 1:k], χl, d, k)
        χl2, d2, χr2 = size(c[i+1])
        c[i+1] = reshape((F.S[1:k] .* F.Vt[1:k, :]) * reshape(c[i+1], χl2, d2 * χr2), k, d2, χr2)
    end
    return c
end

"Dense vector of a short train; site 1 is the most significant digit."
function ttdense(tt)
    M = reshape(tt[1], size(tt[1], 2), size(tt[1], 3))
    P = size(M, 1)
    for c in tt[2:end]
        χl, d, χr = size(c)
        T = reshape(M * reshape(c, χl, d * χr), P, d, χr)
        M = reshape(permutedims(T, (2, 1, 3)), d * P, χr)
        P *= d
    end
    return vec(M)
end

const SHIFT = Dict(:omega => 0, :nu => 1, :nup => 2)

"Split order of the BSE runs: `omega` (ω bits only) or `cycle` (ω and `other` (:nu or :nup) alternately), from bit 1."
split_order(o, other, R) = o == "omega" ? [(:omega, l) for l in 1:R] : vcat([[(:omega, l), (other, l)] for l in 1:R]...)

"The train with bit `b` of variable `var` at site `l` fixed (other entries zeroed, local dimension kept)."
function restrict(tt, var, l, b)
    c = copy(tt); c[l] = copy(tt[l])
    for s in 0:7
        ((s >> SHIFT[var]) & 1) == b || (c[l][:, s+1, :] .= 0)
    end
    TT(c)
end

"""
Patches of `tt` as the BSE driver makes them (src/patching.rs): global budget (τ ‖tt‖)², a node at depth d rounded with
the share budget/2^d and split along `ord[d+1]` while its bond exceeds `cap`. Returns `(prefix, bond)` per patch, with
`prefix` the fixed bits `(variable, bit)` in split order; bond 0 marks a patch dropped because its weight is within its
share.
"""
function partition(tt, τ, cap, ord)
    budget = τ^2 * ttnorm(tt)^2
    done = Tuple{Vector{Tuple{Symbol,Int}},Int}[]
    work = [(Tuple{Symbol,Int}[], tt)]
    while !isempty(work)
        pre, t = pop!(work)
        d = length(pre)
        share = budget / 2.0^d
        if d > 0 && ttnorm(t)^2 <= share
            push!(done, (pre, 0))
            continue
        end
        r = ttround(t; abstol2 = share)
        if maxbond(r) <= cap || d == length(ord)
            push!(done, (pre, maxbond(r)))
            continue
        end
        var, l = ord[d+1]
        for b in 0:1
            push!(work, (vcat(pre, [(var, b)]), restrict(r, var, l, b)))
        end
    end
    return done
end

"Index range [lo, hi] (0-based, inclusive) of one variable on R bits, given its fixed most significant bits."
function index_range(bits, R)
    lo = sum((b << (R - i) for (i, b) in enumerate(bits)); init = 0)
    return lo, lo + 2^(R - length(bits)) - 1
end
bits_of(pre, var) = [b for (v, b) in pre if v == var]
