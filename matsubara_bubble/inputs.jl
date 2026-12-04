# Inputs of the Matsubara bubble (Sec. 5.1, Fig. 14): G(r, τ̄) and G(-r, -τ̄) on R bits per axis, built as in
# G. Grosso's BubbleMatsubara.jl (QTCI of G(k, iν) at tolerance τ, then the quantics Fourier transforms with
# cutoff τ²), saved as cores (χl, 2, χr) in his real-space site order (τ̄ first, then x, y interleaved) with his patch
# split order (real-space sites first).
#   OPENBLAS_NUM_THREADS=1 julia -t N --project=bubble/build_inputs matsubara_bubble/inputs.jl OUTDIR R "mu:beta:tol ..."
#   (from the repository root; VERBOSE=1 prints the TCI sweeps)
using Random, Printf, LinearAlgebra, HDF5
import TensorCrossInterpolation as TCI
import QuanticsGrids as QG
import Quantics
using ITensors
using ITensorMPS: MPS, linkdims, maxlinkdim

const DIM, XI, NPIV = 3, 1, 5

G_matsubara(kx, ky, ν; μ) = 1 / (im * ν + μ + 2cos(kx) + 2cos(ky))

function interpolate_G(R, β, tol, μ)
    x0 = Float64(π)
    grid_k = QG.DiscretizedGrid{2}(R, (-x0, -x0), (x0, x0); unfoldingscheme = :interleaved, includeendpoint = false)
    grid_ν = QG.DiscretizedGrid{1}(R, (-2^R + XI) * π / β, (2^R + XI) * π / β; includeendpoint = false)
    localdims = fill(2, DIM * R)
    nk = 2R
    f(x) = G_matsubara(QG.quantics_to_origcoord(grid_k, x[1:nk])..., QG.quantics_to_origcoord(grid_ν, x[nk+1:end])...; μ)
    parf = TCI.ThreadedBatchEvaluator{ComplexF64}(f, localdims)
    piv = [TCI.optfirstpivot(f, localdims, [rand(1:d) for d in localdims]) for _ in 1:NPIV]
    tt, = TCI.crossinterpolate2(ComplexF64, parf, localdims, piv; normalizeerror = false, tolerance = tol,
                                verbosity = parse(Int, get(ENV, "VERBOSE", "0")))
    return tt
end

# Ĝ(r, τ̄) (ftsign = -1) and Ĝ(-r, -τ̄) (ftsign = +1) with the normalization of Eq. (FTGreensFunc_b), 1/(β N²) for
# N = 2^R. The fermionic source origin (ξ - N)/2 is the same for both signs; the version used for the published Fig. 14
# timings flipped it for ftsign = +1, which multiplied Ĝ(-r, -τ̄) by exp(-2πi j/N) (j: index of τ̄), and lacked the
# factor N^(-1/2) below. Both change no singular value of any bipartition (a product of one-site phases and a
# constant), so the bond dimensions, patches and relative-tolerance truncations of the product are the same.
function fourier_to_real(mps, ftsign, R, β, tol, s)
    morigin = ftsign < 0 ? -2.0^(R - 1) : 2.0^(R - 1)
    forigin = (XI - 2.0^R) / 2
    ft(m, tag, dst, osrc, odst) = Quantics.fouriertransform(m; sign = ftsign, tag, sitesdst = dst, originsrc = osrc,
                                                            origindst = odst, cutoff = tol^2, alg = "zipup")
    a = ft(mps, "kx", s.x, morigin, -2.0^(R - 1))
    b = ft(a, "ky", s.y, morigin, -2.0^(R - 1))
    c = (1 / (β * sqrt(2.0^R))) * ft(b, "n", s.tau, forigin, 0.0)   # three unitary transforms give N^(-3/2)
    real_tensors = reverse([c[2n-1] * c[2n] for n in 1:R])
    freq_tensors = reverse([c[n] for n in (DIM-1)*R+1:DIM*R])
    return Quantics.rearrange_siteinds(MPS(vcat(freq_tensors, real_tensors)), [[q] for q in s.rtau])
end

cores(m::MPS) = [Array{ComplexF64,3}(c) for c in TCI.sitetensors(TCI.TensorTrain(m))]

outdir, R = ARGS[1], parse(Int, ARGS[2]); mkpath(outdir)
for spec in split(ARGS[3])
    μ, β, tol = parse.(Float64, split(spec, ":"))
    path = joinpath(outdir, @sprintf("matsubara_R%d_mu%g_b%g_tol%g.h5", R, μ, β, tol))
    isfile(path) && (println("exists: $path"); continue)
    Random.seed!(1234)
    kx = [Index(2, "Qubit,kx=$i") for i in 1:R]; ky = [Index(2, "Qubit,ky=$i") for i in 1:R]
    nu = [Index(2, "Qubit,n=$i") for i in 1:R]
    s = (x = [Index(2, "Qubit,x=$i") for i in 1:R], y = [Index(2, "Qubit,y=$i") for i in 1:R],
         tau = [Index(2, "Qubit,m=$i") for i in 1:R])
    s = merge(s, (; rtau = vcat(s.tau, collect(Iterators.flatten(zip(s.x, s.y))))))
    t_tci = @elapsed tt = interpolate_G(R, β, tol, μ)
    mps = MPS(TCI.TensorTrain(tt); sites = vcat(collect(Iterators.flatten(zip(kx, ky))), nu))
    @printf("%s TCI done: bond %d (%.0f s)\n", Libc.strftime("%T", time()), maximum(TCI.linkdims(tt)), t_tci); flush(stdout)
    t_ft = @elapsed begin
        gp = fourier_to_real(mps, -1, R, β, tol, s)
        gm = fourier_to_real(mps, +1, R, β, tol, s)
    end
    h5open(path, "w") do h
        for (name, m) in (("Gp", gp), ("Gm", gm))
            g = create_group(h, name)
            for (i, c) in enumerate(cores(m))
                g[@sprintf("core_%02d", i)] = c
            end
        end
        h["split_order"] = vcat(R+1:DIM*R, 1:R)
        for (k, v) in (("mu", μ), ("beta", β), ("tol", tol), ("R", R), ("tci_s", t_tci), ("ft_s", t_ft),
                       ("bond_G", maximum(TCI.linkdims(tt))))
            attributes(h)[k] = v
        end
    end
    @printf("μ %g β %g tol %g R %d: G(k,iν) bond %d (TCI %.0f s); G(r,τ) bonds %d / %d (FT %.0f s)\n", μ, β, tol, R,
            maximum(TCI.linkdims(tt)), t_tci, maxlinkdim(gp), maxlinkdim(gm), t_ft)
    flush(stdout)
end
