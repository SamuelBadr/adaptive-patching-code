# Fig. 15, and the zip-up and ACI points of App. E, for the points δ:β given:
#   patched  the patched zip-up at τ = 1e-2 with the split order saved with the inputs, for χ_p from 10 up to the
#            first cap that leaves both inputs in one patch (the unpatched limit)
#   mono     the unpatched zip-up with the same kernels, τ ∈ MONO_TAUS (for the comparison at matched error)
#   aci      ACI with Ĝ as the initial guess, τ ∈ ACI_TOLS, 2 and 6 minimum sweeps
# Errors against the exact dense product of the two input trains, and the peak resident memory of each run (Linux
# only). Two passes, one after the other; the plots take the shorter time.
#   [PARTS=aci,mono,patched] OPENBLAS_NUM_THREADS=N julia -t N --project=. scripts/fig15.jl "δ:β ..."
# Appends to $RESULTS/fig15_selected.jsonl.
include(joinpath(@__DIR__, "common.jl"))
const OUT = joinpath(RESULTS, "fig15_selected.jsonl")
const CHIS = [10, 11, 13, 15, 17, 20, 23, 26, 30, 35, 40, 46, 53, 61, 70, 81, 93, 107, 123, 142, 163, 187,
              215, 247, 284, 327, 376, 432, 497, 572, 657, 756, 869, 1000]
const TAU = 1e-2
const MONO_TAUS = [3e-2, 2e-2, 1.5e-2, 1e-2, 7e-3, 5e-3]
const ACI_TOLS = [1e-3, 3e-4, 1e-4, 3e-5, 1e-5]
const PARTS = split(get(ENV, "PARTS", "aci,mono,patched"), ",")

"Compile every method on the δ = 0.3, β = 10 inputs with cheap settings (output discarded)."
function warmup()
    (; ta, tb, split_order) = loadpoint(0.3, 10.0)
    A, B = reverse_tt(cores(ta)), reverse_tt(cores(tb))
    nX = norm(dense(A) .* dense(B))
    run_aci(ta, tb, 1e-2)
    with_peak(() -> run_patched(A, B; τ = 0.3, cap = 1024, normX = nX, split_order))
    with_peak(() -> run_mono(A, B; τ = 0.3, normX = nX))
    return nothing
end

function scan_point(δ, β)
    (; ta, tb, split_order) = loadpoint(δ, β)
    A, B = reverse_tt(cores(ta)), reverse_tt(cores(tb))
    X = dense(A) .* dense(B)
    nX, mX = norm(X), maximum(abs, X)
    base = Dict{Symbol,Any}(:config => "selected", :delta => δ, :beta => β, :L => length(A), :bond_in_ao => maxbond(A),
                            :bond_in_gr => maxbond(B), :host => gethostname(), :threads => nthreads(),
                            :blas_threads => BLAS.get_num_threads())
    @printf("δ %g β %g: input bonds %d / %d\n", δ, β, maxbond(A), maxbond(B))
    flush(stdout)
    emit(row) = record(OUT, merge(base, row, Dict(:load => loadavg(), :when => string(now()))))
    err(Y) = errors(dense(Y), X, nX, mX)
    errs = Dict{Any,Tuple{Float64,Float64}}()    # the errors of the first pass, reused in the second
    for rep in 1:2
        "aci" in PARTS && for mi in (2, 6), τ in ACI_TOLS
            (P, info), rss0, peak = with_peak(() -> run_aci(ta, tb, τ; min_iters = mi))
            e = get!(() -> err(reverse_tt(P)), errs, (:aci, τ, mi))
            emit(Dict(:method => "aci", :rep => rep, :tol => τ, :min_iters => mi, :time => info.time,
                      :sweeps => info.sweeps, :bond_out => maxbond(P), :err_frob => e[1], :err_max => e[2],
                      :rss_before_gib => rss0, :peak_gib => peak))
        end
        "mono" in PARTS && for τ in MONO_TAUS
            (Y, m), rss0, peak = with_peak(() -> run_mono(A, B; τ, normX = nX))
            e = get!(() -> err(Y), errs, (:mono, τ))
            emit(Dict(:method => "mono", :rep => rep, :tol => τ, :time => m.time, :round => m.round,
                      :product => m.product, :output => m.output, :bond_round_ao => m.bond_in[1],
                      :bond_round_gr => m.bond_in[2], :bond_out => maxbond(Y), :err_frob => e[1], :err_max => e[2],
                      :npairs => 1, :rss_before_gib => rss0, :peak_gib => peak))
        end
        "patched" in PARTS && for χp in CHIS
            (Y, f), rss0, peak = with_peak(() -> run_patched(A, B; τ = TAU, cap = χp, normX = nX, split_order))
            e = get!(() -> err(Y), errs, (:patched, χp))
            emit(Dict(:method => "patched", :rep => rep, :tol => TAU, :chi_p => χp, :time => f.time,
                      :patch => f.patch, :product => f.product, :merge => f.merge, :npatch_a => f.npatch_a,
                      :npatch_b => f.npatch_b, :npairs => f.npairs, :bond_out => maxbond(Y), :err_frob => e[1],
                      :err_max => e[2], :rss_before_gib => rss0, :peak_gib => peak))
            f.npatch_a == 1 && f.npatch_b == 1 && break     # larger caps: the same single patch
        end
    end
end

warmup()
for p in split(ARGS[1])
    scan_point(parse.(Float64, split(p, ":"))...)
end
