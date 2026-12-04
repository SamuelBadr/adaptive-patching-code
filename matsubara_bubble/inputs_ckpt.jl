# inputs.jl with checkpoints, so that a build survives a reboot: the QTCI state after every sweep and every Fourier-
# transform step are saved to CKPTDIR (atomically, Serialization); a restart with the same arguments resumes from the
# last checkpoint. The QTCI loop is that of TensorCrossInterpolation.optimize! (v0.9.19) with the options used by
# inputs.jl; the random-number state is saved with it, so a resumed run continues as an uninterrupted one would.
#   OPENBLAS_NUM_THREADS=1 julia -t N --project=bubble/build_inputs matsubara_bubble/inputs_ckpt.jl OUTDIR R "mu:beta:tol" [CKPTDIR]
# The Fourier transforms carry the correction of inputs.jl (same fermionic origin for both signs, normalization
# 1/(beta N^2)); the published inputs were built without it, which does not change the product (see inputs.jl).
using Random, Printf, LinearAlgebra, HDF5, Serialization
import TensorCrossInterpolation as TCI
import QuanticsGrids as QG
import Quantics
using ITensors
using ITensorMPS: MPS, linkdims, maxlinkdim

const DIM, XI, NPIV, NCHECK = 3, 1, 5, 3
# MAXITER (env, default 20 as in TensorCrossInterpolation): a resumed run that has done this many sweeps goes on to
# the final one-site sweep and the Fourier transforms without further two-site sweeps.
const MAXITER = parse(Int, get(ENV, "MAXITER", "20"))

G_matsubara(kx, ky, ν; μ) = 1 / (im * ν + μ + 2cos(kx) + 2cos(ky))
stamp() = Libc.strftime("%T", time())
logln(args...) = (println(stamp(), " ", args...); flush(stdout))

"Write `x` to `path` atomically."
function save(path, x)
    serialize(path * ".tmp", x)
    mv(path * ".tmp", path; force = true)
end
load_or(path) = isfile(path) ? deserialize(path) : nothing

function interpolate_G(R, β, tol, μ, ckdir)
    x0 = Float64(π)
    grid_k = QG.DiscretizedGrid{2}(R, (-x0, -x0), (x0, x0); unfoldingscheme = :interleaved, includeendpoint = false)
    grid_ν = QG.DiscretizedGrid{1}(R, (-2^R + XI) * π / β, (2^R + XI) * π / β; includeendpoint = false)
    localdims = fill(2, DIM * R)
    nk = 2R
    f(x) = G_matsubara(QG.quantics_to_origcoord(grid_k, x[1:nk])..., QG.quantics_to_origcoord(grid_ν, x[nk+1:end])...; μ)
    parf = TCI.ThreadedBatchEvaluator{ComplexF64}(f, localdims)
    path = joinpath(ckdir, "tci.jls")
    st = load_or(path)
    if st === nothing
        piv = [TCI.optfirstpivot(f, localdims, [rand(1:d) for d in localdims]) for _ in 1:NPIV]
        st = (; tci = TCI.TensorCI2{ComplexF64}(parf, localdims, piv), errors = Float64[], ranks = Int[],
              ngp = Int[], iter = 0, rng = copy(Random.default_rng()))
        logln("TCI start")
    else
        copy!(Random.default_rng(), st.rng)
        logln("TCI resumed after sweep $(st.iter), rank $(last(st.ranks))")
    end
    (; tci, errors, ranks, ngp) = st
    finder = TCI.DefaultGlobalPivotFinder(nsearch = 5, maxnglobalpivot = 5, tolmarginglobalsearch = 10.0)
    abstol = tol    # normalizeerror = false
    for iter in st.iter+1:MAXITER
        TCI.sweep2site!(tci, parf, 2; iter1 = 1, abstol, maxbonddim = typemax(Int), pivotsearch = :full,
                        strictlynested = false, verbosity = 0, sweepstrategy = :backandforth, fillsitetensors = true)
        push!(errors, TCI.pivoterror(tci))
        gp = finder(TCI.GlobalPivotSearchInput(tci), parf, abstol; verbosity = 0, rng = Random.default_rng())
        TCI.addglobalpivots!(tci, gp)
        push!(ngp, length(gp))
        push!(ranks, TCI.rank(tci))
        save(path, (; tci, errors, ranks, ngp, iter, rng = copy(Random.default_rng())))
        logln("TCI sweep $iter: rank $(last(ranks)), error $(last(errors)), global pivots $(last(ngp))")
        TCI.convergencecriterion(ranks, errors, ngp, abstol, typemax(Int), NCHECK; checkconvglobalpivot = true) &&
            break
    end
    TCI.sweep1site!(tci, parf, abstol = abstol, maxbonddim = typemax(Int))
    return tci
end

"One Fourier branch, every transform step checkpointed (`tag`: plus or minus)."
function fourier_to_real(mps, ftsign, R, β, tol, s, ckdir, tag)
    morigin = ftsign < 0 ? -2.0^(R - 1) : 2.0^(R - 1)
    forigin = (XI - 2.0^R) / 2
    ft(m, t, dst, osrc, odst) = Quantics.fouriertransform(m; sign = ftsign, tag = t, sitesdst = dst, originsrc = osrc,
                                                          origindst = odst, cutoff = tol^2, alg = "zipup")
    steps = [("kx", m -> ft(m, "kx", s.x, morigin, -2.0^(R - 1))),
             ("ky", m -> ft(m, "ky", s.y, morigin, -2.0^(R - 1))),
             ("n", m -> (1 / (β * sqrt(2.0^R))) * ft(m, "n", s.tau, forigin, 0.0))]
    cur = mps
    for (name, step) in steps
        path = joinpath(ckdir, "ft_$(tag)_$(name).jls")
        prev = load_or(path)
        if prev === nothing
            cur = step(cur)
            save(path, cur)
            logln("FT $tag $name: bond $(maxlinkdim(cur))")
        else
            cur = prev
        end
    end
    c = cur
    real_tensors = reverse([c[2n-1] * c[2n] for n in 1:R])
    freq_tensors = reverse([c[n] for n in (DIM-1)*R+1:DIM*R])
    return Quantics.rearrange_siteinds(MPS(vcat(freq_tensors, real_tensors)), [[q] for q in s.rtau])
end

cores(m::MPS) = [Array{ComplexF64,3}(c) for c in TCI.sitetensors(TCI.TensorTrain(m))]

outdir, R = ARGS[1], parse(Int, ARGS[2]); mkpath(outdir)
μ, β, tol = parse.(Float64, split(ARGS[3], ":"))
name = @sprintf("matsubara_R%d_mu%g_b%g_tol%g", R, μ, β, tol)
ckdir = get(ARGS, 4, joinpath(outdir, "ckpt_" * name)); mkpath(ckdir)
path = joinpath(outdir, name * ".h5")
isfile(path) && (println("exists: $path"); exit())
# indices (with their ids) are part of the checkpoint, so the transforms resume on the same sites
idx = load_or(joinpath(ckdir, "indices.jls"))
if idx === nothing
    Random.seed!(1234)
    kx = [Index(2, "Qubit,kx=$i") for i in 1:R]; ky = [Index(2, "Qubit,ky=$i") for i in 1:R]
    nu = [Index(2, "Qubit,n=$i") for i in 1:R]
    s = (x = [Index(2, "Qubit,x=$i") for i in 1:R], y = [Index(2, "Qubit,y=$i") for i in 1:R],
         tau = [Index(2, "Qubit,m=$i") for i in 1:R])
    s = merge(s, (; rtau = vcat(s.tau, collect(Iterators.flatten(zip(s.x, s.y))))))
    idx = (; kx, ky, nu, s, rng = copy(Random.default_rng()))
    save(joinpath(ckdir, "indices.jls"), idx)
else
    copy!(Random.default_rng(), idx.rng)
end
(; kx, ky, nu, s) = idx
mpsfile = joinpath(ckdir, "tci_mps.jls")
mps = load_or(mpsfile)
if mps === nothing
    t_tci = @elapsed tt = interpolate_G(R, β, tol, μ, ckdir)
    mps = MPS(TCI.TensorTrain(tt); sites = vcat(collect(Iterators.flatten(zip(kx, ky))), nu))
    save(mpsfile, mps)
    logln(@sprintf("TCI done: bond %d (%.0f s in this run)", maxlinkdim(mps), t_tci))
end
t_ft = @elapsed begin
    gp = fourier_to_real(mps, -1, R, β, tol, s, ckdir, "plus")
    gm = fourier_to_real(mps, +1, R, β, tol, s, ckdir, "minus")
end
h5open(path * ".tmp", "w") do h
    for (n, m) in (("Gp", gp), ("Gm", gm))
        g = create_group(h, n)
        for (i, c) in enumerate(cores(m))
            g[@sprintf("core_%02d", i)] = c
        end
    end
    h["split_order"] = vcat(R+1:DIM*R, 1:R)
    for (k, v) in (("mu", μ), ("beta", β), ("tol", tol), ("R", R), ("bond_G", maxlinkdim(mps)))
        attributes(h)[k] = v
    end
end
mv(path * ".tmp", path)
logln(@sprintf("%s: G(k,iν) bond %d; G(r,τ) bonds %d / %d (FT %.0f s in this run)", name, maxlinkdim(mps),
               maxlinkdim(gp), maxlinkdim(gm), t_ft))
