# Shared by the benchmark scripts: the inputs of a Fig. 15 point ($DATA/realbubble_d<δ>_b<β>.h5, default ../data), the
# methods (patched and unpatched zip-up from ../src/PatchedProduct.jl, ACI), errors against the exact dense product
# and the peak memory of a run. Results go to $RESULTS (default ../out).
using Printf, Random, LinearAlgebra, JSON, Dates, HDF5
using Base.Threads: nthreads
import TensorCrossInterpolation as TCI
import AlternatingCrossInterpolation as ACI
include(joinpath(@__DIR__, "..", "src", "PatchedProduct.jl"))
using .PatchedProduct
const DATA = get(ENV, "DATA", joinpath(@__DIR__, "..", "data"))
const RESULTS = get(ENV, "RESULTS", joinpath(@__DIR__, "..", "out"))

"Matrix (prefix, χ) of the contraction of cores (χl, d, χr), first core's digit slowest."
function contract_chain(cs)
    M = reshape(cs[1], :, size(cs[1], 3))
    for c in cs[2:end]
        χl, d, χr = size(c)
        T = reshape(M * reshape(c, χl, d * χr), :, d, χr)
        M = reshape(permutedims(T, (2, 1, 3)), :, χr)
    end
    return M
end

"Dense values of a train (cores (χl, d, χr)) as a 2^h × 2^(L-h) matrix, h = L ÷ 2."
function dense(cores)
    h = length(cores) ÷ 2
    left = contract_chain(cores[1:h])
    right = contract_chain([permutedims(c, (3, 2, 1)) for c in reverse(cores[h+1:end])])
    return left * transpose(right)
end

"Relative Frobenius and max-norm distance of Y from X (norms nX, mX)."
function errors(Y, X, nX, mX)
    s = 0.0; m = 0.0
    @inbounds for i in eachindex(X)
        d = abs(Y[i] - X[i]); s += d^2; m = max(m, d)
    end
    return sqrt(s) / nX, m / mX
end

cores(tt::TCI.TensorTrain) = TT([Array{ComplexF64,3}(c) for c in TCI.sitetensors(tt)])
tt_of(c) = TCI.TensorTrain{ComplexF64,3}([Array{ComplexF64,3}(x) for x in c])

"Site order reversed. After the Fourier transform the finest digits come first (t=R_t, r1=R, r2=R, …, t=1); patching
splits on leading sites, so it gets the reversed trains (coarse digits first)."
reverse_tt(tt) = TT([permutedims(c, (3, 2, 1)) for c in reverse(tt)])

"""The inputs of one Fig. 15 point: `ta`, `tb` (conj(Â) and Ĝ as TCI trains, original site order) and `split_order`
(the paper's patch split order as sites of the reversed trains)."""
function loadpoint(δ, β)
    h5open(joinpath(DATA, @sprintf("realbubble_d%g_b%g.h5", δ, β))) do h
        tt(g) = TCI.TensorTrain{ComplexF64,3}([read(h[g], k) for k in sort(keys(h[g]))])
        (; ta = tt("conj_A"), tb = tt("G"), split_order = read(h, "split_order"))
    end
end

"ACI with Ĝ as the initial guess and relative tolerance τ; the result as cores in the original site order."
function run_aci(ta, tb, τ; min_iters = 2)
    Random.seed!(1)
    GC.gc()
    t = @elapsed (p, ranks, errs) = ACI.elementwise(*, [ta, tb];
        truncationparameters = ACI.TruncationParameters(typemax(Int), τ, true), min_iters,
        initial_guess = deepcopy(tb))
    return cores(p), (; time = t, sweeps = length(ranks))
end

"The patched zip-up on reversed trains: patch both inputs, multiply the compatible pairs, merge."
function run_patched(A, B; τ, cap, normX, split_order)
    GC.gc()
    t0 = time()
    PA, PB, pos = patch_inputs(A, B; cap, reltol = τ, split_order)
    tpatch = time() - t0
    GC.gc()
    X, pt = patched_product(PA, PB, pos; τ, normX)
    return X, (; patch = tpatch, product = pt.product, merge = pt.merge, time = tpatch + pt.product + pt.merge,
               npatch_a = length(PA), npatch_b = length(PB), npairs = pt.npairs)
end

"The unpatched zip-up with the same kernels on reversed trains."
function run_mono(A, B; τ, normX)
    GC.gc()
    return mono_product(A, B; τ, normX)
end

loadavg() = parse(Float64, split(read("/proc/loadavg", String))[1])

"A field of /proc/self/status in GiB (VmRSS, VmHWM)."
function status_gib(key)
    for l in eachline("/proc/self/status")
        startswith(l, key) && return parse(Int, split(l)[2]) / 2^20
    end
    return NaN
end

"Run `f()` after a full GC and a reset of the high-water mark; returns `(result, rss_before, peak)` in GiB."
function with_peak(f)
    GC.gc()
    try
        write("/proc/self/clear_refs", "5")
    catch
    end
    rss0 = status_gib("VmRSS:")
    r = f()
    return r, rss0, status_gib("VmHWM:")
end

"Append `row` to the JSON-lines file `path` and print it (without its vector fields)."
function record(path, row)
    mkpath(dirname(path))
    open(path, "a") do io
        println(io, JSON.json(row))
    end
    println(JSON.json(Dict(k => v for (k, v) in row if !(v isa AbstractVector))))
    flush(stdout)
end
