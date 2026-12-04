# Patching with ACI on both sides (App. E), for the element-wise product conj(Â)·Ĝ at the Fig. 15 points given:
#   aci_mono     ACI on the whole product (initial guess Ĝ), absolute tolerance tol_abs = τ_aci·max|X|, 2 and 6
#                minimum sweeps
#   aci_patched  the patches of the patched zip-up, every compatible pair multiplied by ACI with the same absolute
#                tolerance, merged as in the patched zip-up;
#                (i) χ_p scan at τ_p = 1e-2, τ_aci = 1e-4, (ii) error against time: τ_p ∈ TP, τ_aci = τ_p/30,
#                τ_p/100, τ_p/300, at two caps
# One global scale for all tolerances: ACI uses one absolute tolerance for every pair and for the whole product;
# patching and merging use the budgets of the patched zip-up. Errors against the exact dense product. The zip-up rows
# are in fig15_selected.jsonl and front_selected.jsonl (fig15.jl, front.jl).
#   [PARTS=mono,scan,front] OPENBLAS_NUM_THREADS=N julia -t N --project=. scripts/aci_vs_patched.jl "δ:β ..."
# Appends to $RESULTS/aci_vs_patched.jsonl.
include(joinpath(@__DIR__, "common.jl"))
const OUT = joinpath(RESULTS, "aci_vs_patched.jsonl")
const PARTS = split(get(ENV, "PARTS", "mono,scan,front"), ",")
const CHIS = [10, 13, 17, 23, 30, 40, 53, 70, 93, 123, 163, 215, 284, 376, 497, 657, 869, 1149]
const ACI_TOLS = [1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]
const TP = [3e-2, 1e-2, 5e-3, 2.5e-3, 1e-3]
# caps for the fronts: the best χ_p of the patched zip-up (fig15.jl), and one about 3x larger
const FRONT_CAPS = Dict(0.1 => [142, 376], 0.2 => [107, 284], 0.3 => [81, 215])

"ACI of the element-wise product of two trains with absolute tolerance `tol_abs` (initial guess: b)."
function aci_cores(a, b, tol_abs; min_iters = 2)
    ta, tb = tt_of(a), tt_of(b)
    p, ranks, _ = ACI.elementwise(*, [ta, tb];
        truncationparameters = ACI.TruncationParameters(typemax(Int), tol_abs, false), min_iters,
        initial_guess = deepcopy(tb))
    return cores(p), length(ranks)
end

"ACI on the whole product of the (reversed) trains A, B."
function run_aci_mono(A, B; tol_abs, min_iters = 2)
    GC.gc()
    t = @elapsed (P, sweeps) = aci_cores(A, B, tol_abs; min_iters)
    return P, (; time = t, sweeps)
end

"The patches of the patched zip-up and the compatible pairs on their common refinement: `(pairs, pos, stats)`."
function patch_for_products(A, B; τ, cap, split_order)
    GC.gc()
    t = @elapsed (PA, PB, pos) = patch_inputs(A, B; cap, reltol = τ, split_order)
    pairs = refine_common(PA, PB, pos)
    return pairs, pos, (; patch = t, npatch_a = length(PA), npatch_b = length(PB), npairs = length(pairs),
                        bond_patch = maximum(max(maxbond(a), maxbond(b)) for (_, a, b) in pairs))
end

"ACI on every pair (absolute tolerance tol_abs), then the merge with the budget τ²‖X̃‖² of the patched zip-up."
function run_aci_patched(pairs, pos; τ, tol_abs, min_iters = 2)
    GC.gc()
    t0 = time()
    out = Vector{Patch}(undef, length(pairs))
    sweeps = 0
    for (i, (prefix, a, b)) in enumerate(pairs)
        c, s = aci_cores(a, b, tol_abs; min_iters)
        out[i] = Patch(prefix, c)
        sweeps = max(sweeps, s)
    end
    tprod = time() - t0
    bond_pair = maximum(maxbond(p.tt) for p in out)
    t1 = time()
    X = merge_patches(out; abstol2 = τ^2 * sum(ttnorm(p.tt)^2 for p in out), pos)
    return X, (; product = tprod, merge = time() - t1, sweeps, bond_pair_max = bond_pair)
end

function bench(δ, β)
    (; ta, tb, split_order) = loadpoint(δ, β)
    A, B = reverse_tt(cores(ta)), reverse_tt(cores(tb))
    X = dense(A) .* dense(B)
    nX, mX = norm(X), maximum(abs, X)
    base = Dict{Symbol,Any}(:delta => δ, :beta => β, :L => length(A), :bond_in_ao => maxbond(A),
                            :bond_in_gr => maxbond(B), :max_abs_X => mX, :host => gethostname(),
                            :threads => nthreads(), :blas_threads => BLAS.get_num_threads())
    emit(row) = record(OUT, merge(base, row, Dict(:load => loadavg(), :when => string(now()))))
    err(Y) = errors(dense(Y), X, nX, mX)
    @printf("δ %g β %g: L %d, input bonds %d / %d\n", δ, β, length(A), maxbond(A), maxbond(B)); flush(stdout)

    if "mono" in PARTS
        for mi in (2, 6), τa in ACI_TOLS
            (P, info), r0, pk = with_peak(() -> run_aci_mono(A, B; tol_abs = τa * mX, min_iters = mi))
            e = err(P)
            emit(Dict(:method => "aci_mono", :tol_aci => τa, :min_iters => mi, :time => info.time, :sweeps => info.sweeps,
                      :bond_out => maxbond(P), :err_frob => e[1], :err_max => e[2], :mem_gib => pk - r0))
        end
    end
    if "scan" in PARTS
        τp, τa = 1e-2, 1e-4
        for χp in CHIS
            pairs, pos, ps = patch_for_products(A, B; τ = τp, cap = χp, split_order)
            (Y, f), r0, pk = with_peak(() -> run_aci_patched(pairs, pos; τ = τp, tol_abs = τa * mX))
            e = err(Y)
            emit(Dict(:method => "aci_patched", :part => "scan", :tol_patch => τp, :tol_aci => τa, :chi_p => χp,
                      :time => ps.patch + f.product + f.merge, :patch => ps.patch, :product => f.product, :merge => f.merge,
                      :npatch_a => ps.npatch_a, :npatch_b => ps.npatch_b, :npairs => ps.npairs, :bond_patch => ps.bond_patch,
                      :bond_pair_max => f.bond_pair_max, :bond_out => maxbond(Y), :err_frob => e[1], :err_max => e[2],
                      :mem_gib => pk - r0))
            ps.npatch_a == 1 && ps.npatch_b == 1 && break
        end
    end
    if "front" in PARTS
        for χp in FRONT_CAPS[δ], τp in TP
            pairs, pos, ps = patch_for_products(A, B; τ = τp, cap = χp, split_order)
            for κ in (30, 100, 300)
                τa = τp / κ
                (Y, f), r0, pk = with_peak(() -> run_aci_patched(pairs, pos; τ = τp, tol_abs = τa * mX))
                e = err(Y)
                emit(Dict(:method => "aci_patched", :part => "front", :tol_patch => τp, :tol_aci => τa, :chi_p => χp,
                          :time => ps.patch + f.product + f.merge, :patch => ps.patch, :product => f.product,
                          :merge => f.merge, :npairs => ps.npairs, :bond_out => maxbond(Y), :err_frob => e[1],
                          :err_max => e[2], :mem_gib => pk - r0))
            end
        end
    end
end

"Compile every method on the δ = 0.3, β = 10 inputs with cheap settings (output discarded)."
function warmup()
    (; ta, tb, split_order) = loadpoint(0.3, 10.0)
    A, B = reverse_tt(cores(ta)), reverse_tt(cores(tb))
    mX = maximum(abs, dense(A) .* dense(B))
    run_aci_mono(A, B; tol_abs = 1e-2 * mX)
    pairs, pos, _ = patch_for_products(A, B; τ = 0.3, cap = 1024, split_order)
    run_aci_patched(pairs, pos; τ = 0.3, tol_abs = 1e-2 * mX)
    return nothing
end

warmup()
for p in split(ARGS[1])
    bench(parse.(Float64, split(p, ":"))...)
end
