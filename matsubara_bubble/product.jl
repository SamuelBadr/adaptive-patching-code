# Times the patched and monolithic element-wise product Π(r, τ̄) = G(r, τ̄) G(-r, -τ̄) of one input file of inputs.jl
# with the kernels of the Fig. 15 code (release bubble/src/PatchedProduct.jl).
#   OPENBLAS_NUM_THREADS=N julia -t N --project=bubble matsubara_bubble/product.jl FILE "chi_p ..." [mono|nomono]
# (from the repository root). One JSON line per run on stdout, progress on stderr; PASS (env) is copied into the rows.
# The truncation budget needs ‖G₊G₋‖; it is estimated by monolithic products at τ = 1e-3, repeated until it changes by
# less than 1e-3. Each patched result is compared with the monolithic one of the same run (`dist_to_mono`);
# REF=tight adds the relative distance to a monolithic product at τ/10 (`err`; costs more than the run itself).
using Printf, LinearAlgebra, HDF5, JSON, Dates, Random
include(joinpath(@__DIR__, "..", "bubble", "src", "PatchedProduct.jl"))
using .PatchedProduct

"⟨X, Y⟩ of two trains with cores (χl, d, χr)."
function ttdot(X, Y)
    E = ones(ComplexF64, 1, 1)
    for (x, y) in zip(X, Y)
        a, d, b = size(x); c, _, e = size(y)
        T = reshape(transpose(reshape(conj(x), a, d * b)) * E, d, b, c)       # (d, b, c)
        T = reshape(permutedims(T, (2, 3, 1)), b, c * d)                     # (b, c d)
        E = T * reshape(y, c * d, e)                                          # (b, e)
    end
    return E[1, 1]
end
ttdist(X, Y) = sqrt(max(real(ttdot(X, X) + ttdot(Y, Y) - 2real(ttdot(X, Y))), 0.0))

function load(path)
    h5open(path) do h
        tt(g) = TT([read(h[g], k) for k in sort(keys(h[g]))])
        (; A = tt("Gp"), B = tt("Gm"), split_order = read(h, "split_order"),
           attrs = Dict(k => read_attribute(h, k) for k in keys(attributes(h))))
    end
end

path, chis = ARGS[1], parse.(Int, split(ARGS[2]))
domono = get(ARGS, 3, "mono") == "mono"
(; A, B, split_order, attrs) = load(path)
τ = attrs["tol"]
@printf(stderr, "%s: bonds %d / %d, L %d\n", basename(path), maxbond(A), maxbond(B), length(A)); flush(stderr)

# warm-up on a truncated copy (compilation only)
let a = [c[1:min(end, 4), :, 1:min(end, 4)] for c in A], b = [c[1:min(end, 4), :, 1:min(end, 4)] for c in B]
    mono_product(a, b; τ = 1e-2, normX = 1.0); patch_inputs(a, b; cap = 2, reltol = 1e-2, split_order)
end

global nX = ttnorm(A) * ttnorm(B)
for it in 1:6
    t = @elapsed (Y, _) = mono_product(A, B; τ = 1e-3, normX = nX)
    n = ttnorm(Y)
    @printf(stderr, "norm estimate %d: %.6e (%.1f s)\n", it, n, t); flush(stderr)
    done = abs(n - nX) < 1e-3 * n
    global nX = n
    done && break
end

const USEREF = get(ENV, "REF", "none") == "tight"
if USEREF
    tref = @elapsed (Yref, _) = mono_product(A, B; τ = τ / 10, normX = nX)
    @printf(stderr, "reference (mono, τ/10): bond %d, %.1f s\n", maxbond(Yref), tref); flush(stderr)
    nref = ttnorm(Yref)
end
Ymono = nothing
errs(Y) = USEREF ? Dict("err" => ttdist(Y, Yref) / nref) :
          Ymono === nothing ? Dict{String,Any}() : Dict("dist_to_mono" => ttdist(Y, Ymono) / ttnorm(Ymono))
function row(d)
    base = Dict("file" => basename(path), "tau" => τ, "bond_in" => maxbond(A), "pass" => get(ENV, "PASS", ""),
                "host" => gethostname(), "blas_threads" => LinearAlgebra.BLAS.get_num_threads(),
                "when" => string(now()), "threads" => Threads.nthreads())
    println(JSON.json(merge(base, d)))
    flush(stdout)
end
if domono
    GC.gc()
    t = @elapsed (Y, m) = mono_product(A, B; τ, normX = nX)
    row(merge(Dict("method" => "mono", "time" => t, "bond_out" => maxbond(Y)), errs(Y)))
    global Ymono = Y
end
for χp in chis
    GC.gc()
    t0 = time()
    PA, PB, pos = patch_inputs(A, B; cap = χp, reltol = τ, split_order)
    tp = time() - t0
    X, pt = patched_product(PA, PB, pos; τ, normX = nX)
    row(merge(Dict("method" => "patched", "chi_p" => χp, "time" => tp + pt.product + pt.merge, "patch" => tp,
             "product" => pt.product, "merge" => pt.merge, "npatch_a" => length(PA), "npatch_b" => length(PB),
             "npairs" => pt.npairs, "bond_out" => maxbond(X)), errs(X)))
    flush(stdout)
    length(PA) == 1 && length(PB) == 1 && break     # larger caps: the same single patch
end
