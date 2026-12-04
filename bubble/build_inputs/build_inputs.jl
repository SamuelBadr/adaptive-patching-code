# The inputs of the element-wise product of Fig. 15, conj(Â)(-r,-t) and Ĝᴿ(r,t), for points (δ, β): TCI of the
# occupied spectral function Aᵒ(ν, k) and of Gᴿ(ν, k) of the square lattice (D = 2, μ = 1) at tolerance 1e-3, on
# R_ν + 1 = 12 frequency bits (a grid padded to [-2ω_max, 2ω_max), the functions zero outside [-ω_max, ω_max)) and
# R_k = 8 bits per momentum direction, interleaved, then the forward quantics Fourier transform to (t, r). Writes
# OUTDIR/realbubble_d<δ>_b<β>.h5 in the layout of the published inputs (groups conj_A and G with the cores (χl, d, χr),
# site 1 first; split_order: the patch split order as sites of the reversed trains).
# TCI draws random pivots (seeded with 1 per point), so the result depends on the package versions and on the number
# of threads; the published inputs were built with 12 threads and Julia 1.13.1.
#   OPENBLAS_NUM_THREADS=N julia -t N --project=build_inputs build_inputs/build_inputs.jl OUTDIR "δ:β ..."   (from bubble/)
using Random, Printf, LinearAlgebra, HDF5
import TensorCrossInterpolation as TCI
import QuanticsGrids as QG
import Quantics
using ITensors
import ITensorMPS: MPS, siteinds, linkdims

const D, MU, TOL = 2, 1.0, 1e-3
const RNU, RK = 11, 8

dispersion(k...) = -2 * sum(cos, k; init=0.0)
greens_function_retarded(w, k...; delta, mu) = 1 / (w + mu - dispersion(k...) + im * delta)
spectral_function(w, k...; delta, mu) = -1 / π * imag(greens_function_retarded(w, k...; delta, mu))
fermi_distribution(w; beta) = 1 / (1 + exp(beta * w))
occupied_spectral_function(w, k...; delta, mu, beta) = fermi_distribution(w; beta) * spectral_function(w, k...; delta, mu)

"Elements of the iterators taken in turn, one from each, until all are exhausted."
function interleave(iters...)
    refs = [(it, p[2], p[1]) for it in iters for p in (iterate(it),) if p !== nothing]
    out = promote_type(eltype.(iters)...)[]
    while !isempty(refs)
        i = 1
        while i <= length(refs)
            it, st, v = refs[i]
            push!(out, v)
            nxt = iterate(it, st)
            if nxt === nothing
                deleteat!(refs, i)
            else
                refs[i] = (it, nxt[2], nxt[1])
                i += 1
            end
        end
    end
    out
end

"Grid of (ν, k1, …, kD), ν on Rnu + 1 bits over [-2wmax, 2wmax), each k on Rk bits over [-π, π), bits interleaved."
function create_grid(Rnu, Rk, wmax, D)
    k_symbols = [Symbol("k", d) for d in 1:D]
    ks = [[[(k_symbols[d], r)] for r in 1:Rk] for d in 1:D]
    nus = [[(:nu, r)] for r in 1:Rnu+1]
    grid = QG.DiscretizedGrid((:nu, k_symbols...), interleave(nus, ks...);
                              lower_bound = (-2wmax, ntuple(Returns(-1π), D)...),
                              upper_bound = (+2wmax, ntuple(Returns(+1π), D)...))
    return grid, fill(2, Rnu + 1 + D * Rk)
end

"TCI of the function f(ν, k...) on the grid, zero outside [-wmax, wmax), as an MPS on `sites`."
function tci_mps(::Type{T}, f, grid, localdims, wmax, sites) where {T}
    function qf(x)
        coords = QG.quantics_to_origcoord(grid, x)
        -wmax <= coords[1] < wmax ? f(coords...) : zero(T)
    end
    parf = TCI.ThreadedBatchEvaluator{T}(qf, localdims)
    pivots = [TCI.optfirstpivot(qf, localdims, [rand(1:d) for d in localdims]) for _ in 1:20]
    tci, = TCI.crossinterpolate2(T, parf, localdims, pivots; normalizeerror = false, tolerance = TOL, maxiter = 10,
                                 verbosity = 0)
    return MPS(TCI.TensorTrain(tci); sites)
end

"Quantics Fourier transform from (ν, k) to (t, r), with the factor of the continuum transform."
function forward_fourier_transform(mps, sites_t, sites_r, grid)
    factor = prod((QG.upper_bound(grid) .- QG.lower_bound(grid)) ./ 2 .^ QG.grid_Rs(grid))
    Rt = length(sites_t)
    out = Quantics.fouriertransform(mps; sign = -1, tag = "nu", sitesdst = sites_t, originsrc = 2^(Rt - 1),
                                    origindst = 2^(Rt - 1), cutoff = TOL^2)
    factor *= sqrt(2^Rt)
    for d in 1:D
        Rd = length(sites_r[d])
        out = Quantics.fouriertransform(out; sign = -1, tag = "k$(d)", sitesdst = sites_r[d], originsrc = 2^(Rd - 1),
                                        origindst = 2^(Rd - 1), cutoff = TOL^2)
        factor *= sqrt(2^Rd)
    end
    factor /= (2π)^(D + 1)
    return factor * out
end

outdir = ARGS[1]; mkpath(outdir)
for spec in split(ARGS[2])
    δ, β = parse.(Float64, split(spec, ":"))
    path = joinpath(outdir, @sprintf("realbubble_d%g_b%g.h5", δ, β))
    isfile(path) && (println("exists: $path"); continue)
    Random.seed!(1)
    t0 = time()
    wmax = 2 / sqrt(3π) * sqrt(δ / 1e-5)          # the tails of A beyond wmax carry a weight below 1e-5
    grid, localdims = create_grid(RNU, RK, wmax, D)
    sites_nu = [Index(2, "Qubit,nu=$(r)") for r in 1:RNU+1]
    sites_k = ntuple(d -> [Index(2, "Qubit,k$(d)=$(r)") for r in 1:RK], D)
    sites_t = [Index(2, "Qubit,t=$(r)") for r in 1:RNU+1]
    sites_r = ntuple(d -> [Index(2, "Qubit,r$(d)=$(r)") for r in 1:RK], D)
    sites_knu = interleave(sites_nu, sites_k...)
    mps_ao = tci_mps(Float64, (w, k...) -> occupied_spectral_function(w, k...; delta = δ, mu = MU, beta = β), grid,
                     localdims, wmax, sites_knu)
    mps_gr = tci_mps(ComplexF64, (w, k...) -> greens_function_retarded(w, k...; delta = δ, mu = MU), grid,
                     localdims, wmax, sites_knu)
    ft_ao = forward_fourier_transform(mps_ao, sites_t, sites_r, grid)
    ft_gr = forward_fourier_transform(mps_gr, sites_t, sites_r, grid)
    secs = time() - t0
    ta, tb = TCI.TensorTrain(conj(ft_ao)), TCI.TensorTrain(ft_gr)
    po = indexin(interleave(sites_t, sites_r...), siteinds(ft_gr))
    h5open(path, "w") do h
        for (name, tt) in (("conj_A", ta), ("G", tb))
            g = create_group(h, name)
            for (i, c) in enumerate(TCI.sitetensors(tt))
                g[@sprintf("core_%02d", i)] = Array{ComplexF64,3}(c)
            end
        end
        h["split_order"] = Vector{Int}(length(po) + 1 .- po)
        for (k, v) in (("delta", δ), ("beta", β), ("Rnu", RNU), ("Rk", RK), ("inputs_s", secs))
            attributes(h)[k] = v
        end
        attributes(h)["description"] = "Inputs of the real-frequency bubble benchmark: cores (chi_l, d, chi_r) of " *
            "conj(A_hat)(-r,-t) [conj_A] and G_hat^R(r,t) [G] after TCI (tolerance 1e-3) and forward quantics Fourier " *
            "transform; split_order: patch split order (sites of the reversed trains, 1-based)"
    end
    @printf("δ %g β %g: bonds %d / %d, built in %.0f s -> %s\n", δ, β, maximum(linkdims(ft_ao)),
            maximum(linkdims(ft_gr)), secs, path)
    flush(stdout)
end
