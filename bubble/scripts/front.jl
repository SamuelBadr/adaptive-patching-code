# Error against time of the element-wise product conj(Â)·Ĝ at one Fig. 15 point (App. E), the methods of fig15.jl:
#   patched  the patched zip-up at χ_p ∈ CHIS and τ ∈ TAUS
#   mono     the unpatched zip-up, τ ∈ MONO_TAUS
#   aci      ACI with Ĝ as the initial guess, τ ∈ ACI_TOLS, 2 and 6 minimum sweeps
# Errors against the exact dense product; one pass.
#   OPENBLAS_NUM_THREADS=N julia -t N --project=. scripts/front.jl "δ:β" ["CHIS"] ["TAUS"] ["MONO_TAUS"]
# Appends to $RESULTS/front_selected.jsonl.
include(joinpath(@__DIR__, "common.jl"))
const OUT = joinpath(RESULTS, "front_selected.jsonl")
const ACI_TOLS = [1e-3, 1e-4, 1e-5, 1e-6]

δ, β = parse.(Float64, split(ARGS[1], ":"))
chis = length(ARGS) >= 2 ? parse.(Int, split(ARGS[2])) : [61, 142]
taus = length(ARGS) >= 3 ? parse.(Float64, split(ARGS[3])) : [3e-2, 1e-2, 5e-3, 2.5e-3, 1e-3]
mono_taus = length(ARGS) >= 4 ? parse.(Float64, split(ARGS[4])) : [2.5e-3, 1e-3]
(; ta, tb, split_order) = loadpoint(δ, β)
A, B = reverse_tt(cores(ta)), reverse_tt(cores(tb))
X = dense(A) .* dense(B)
nX, mX = norm(X), maximum(abs, X)
base = Dict{Symbol,Any}(:config => "selected", :delta => δ, :beta => β, :host => gethostname(),
                        :threads => nthreads(), :blas_threads => BLAS.get_num_threads())
emit(row) = record(OUT, merge(base, row, Dict(:load => loadavg(), :when => string(now()))))
err(Y) = errors(dense(Y), X, nX, mX)
# compile on the real inputs with a cheap setting
run_patched(A, B; τ = 0.3, cap = 1024, normX = nX, split_order)
run_aci(ta, tb, 1e-2)
for mi in (2, 6), τ in ACI_TOLS
    (P, info), rss0, peak = with_peak(() -> run_aci(ta, tb, τ; min_iters = mi))
    e = err(reverse_tt(P))
    emit(Dict(:method => "aci", :tol => τ, :min_iters => mi, :time => info.time, :sweeps => info.sweeps,
              :bond_out => maxbond(P), :err_frob => e[1], :err_max => e[2], :mem_gib => peak - rss0))
end
for χp in chis, τ in taus
    (Y, f), rss0, peak = with_peak(() -> run_patched(A, B; τ, cap = χp, normX = nX, split_order))
    e = err(Y)
    emit(Dict(:method => "patched", :tol => τ, :chi_p => χp, :time => f.time, :patch => f.patch,
              :product => f.product, :merge => f.merge, :npairs => f.npairs, :bond_out => maxbond(Y),
              :err_frob => e[1], :err_max => e[2], :mem_gib => peak - rss0))
end
for τ in mono_taus
    (Y, m), rss0, peak = with_peak(() -> run_mono(A, B; τ, normX = nX))
    e = err(Y)
    emit(Dict(:method => "mono", :tol => τ, :time => m.time, :bond_out => maxbond(Y),
              :err_frob => e[1], :err_max => e[2], :mem_gib => peak - rss0))
end
