#!/usr/bin/env julia
#
# ==============================================================================
#
#  The bare Matsubara Green's function on the 2D nearest-neighbour
#  tight-binding lattice is
#
#      G(kx, ky, iν) = 1 / ( iν + μ + 2cos(kx) + 2cos(ky) )
#
#  and the bubble (particle-hole) diagram is a convolution in (k, iν),
#
#      Π(q, iω) = -(1/βN) Σ_{k,ν} G(k, iν) G(k+q, iν+iω) .
#
#  By the convolution theorem this becomes an ELEMENTWISE product in the
#  conjugate (real space, imaginary time) domain:
#
#      Π(r, τ) = G(r, τ) · G(-r, -τ) .
#
#  That is what makes the calculation tractable: the convolution is expensive
#  in (k, ν), the elementwise product is cheap in (r, τ), and the two domains
#  are connected by a quantics Fourier transform whose cost is controlled by
#  the bond dimension rather than by the 2^R grid size.
#
#  The route taken here is therefore
#
#      G(k, iν)  --QTCI-->  tensor train
#                --QFT-->   G(r, τ)  and  G(-r, -τ)
#                --patch--> patched representations
#                --×-->     Π(r, τ)
#                --QFT-->   Π(q, iν)
#
#  Each axis is discretised on R qubits, so the full grid is 2^(3R) points held
#  as a 3R-site tensor train. Momentum is discretised on [-π, π)² with the kx
#  and ky registers interleaved and the fermionic Matsubara axis appended at
#  the end; the Fourier transform reverses bit significance, so the real-space
#  representation is re-fused into imaginary time first, then (x, y)
#  interleaved.
#
#  The elementwise product is the rank-inflating step: multiplying two tensor
#  trains multiplies their bond dimensions. The two factors are therefore first
#  partitioned into patches of capped bond dimension and multiplied patchwise,
#  trading a larger number of small blocks for a much smaller D^4 cost in each.
#
#  The whole calculation runs in one session and reports ONE total wall time.
# ==============================================================================
 
# ------------------------------------------------------------------------------
# Environment and workers
# ------------------------------------------------------------------------------
 
using Distributed #, SlurmClusterManager
 
# Uncomment to spread the elementwise product across a cluster or extra local
# processes; PARALLEL_MODE below must then be set to :distributed.
# ENV["JULIA_WORKER_TIMEOUT"] = "300"
# addprocs(SlurmManager())
# addprocs(2)
 
# Defined on the master and on every worker in one shot, so the Pkg block below
# also works once addprocs is actually used.
@everywhere const WORK_DIR = joinpath(ENV["HOME"], "QTCI/MyScripts/Bubble/")
 
@everywhere begin
    using Pkg
    Pkg.activate(WORK_DIR)
    Pkg.instantiate()
    Pkg.precompile()
end
 
@everywhere begin
    import PartitionedMPSs:
        PartitionedMPSs,
        Projector,
        project,
        SubDomainMPS,
        PartitionedMPS,
        contract,
        projcontract,
        default_cutoff,
        default_maxdim,
        automul,
        elemmul
 
    using Base.Threads
end
 
using Dates
using ITensors
using ITensorMPS
using Quantics: Quantics
import QuanticsGrids as QG
import TensorCrossInterpolation as TCI
import TCIAlgorithms as TCIA
 
using DataFrames
using CSV
using Serialization
using LinearAlgebra
using Random
 
const CODE_DIRECTORY = joinpath(ENV["HOME"], "QTCI/MyScripts/GeneralScripts/")
 
const TIMESTAMP = Dates.format(now(), "yyyy-mm-dd_HHMMSS")
 
# ------------------------------------------------------------------------------
# Parameter counting
# ------------------------------------------------------------------------------
# Counts STORED PARAMETERS, i.e. Σ_i prod(size(A_i)) over the site tensors --
# the memory footprint of the representation, not the number of function
# evaluations performed during interpolation. Both methods are needed: the
# TensorTrain one for the interpolation, the patching and the product (where it
# is applied to `ProjTensorTrain.data`), the MPS one for the final result.
 
"""
    funcEvaluations(tt::TCI.TensorTrain; projector=nothing)
 
Number of stored parameters of a tensor train. With a `projector`, only site
tensors whose projector entry is unset (`prod(...) == 0`) are counted.
"""
function funcEvaluations(
    tt::TCI.TensorTrain{T,N}; projector::Union{TCIA.Projector,Nothing}=nothing
) where {T,N}
    N_evaluations = 0
    if projector !== nothing
        prod.(projector.sitedims) == prod.(TCI.sitedims(tt)) || error(
            "sitedims mismatch projector=$(projector.sitedims) and tt=$(TCI.sitedims(tt))",
        )
 
        for (i, tensor) in enumerate(tt.sitetensors)
            if prod(projector.data[i]) == 0
                N_evaluations += prod(size(tensor))
            end
        end
    else
        for tensor in tt.sitetensors
            N_evaluations += prod(size(tensor))
        end
    end
    return N_evaluations
end
 
"""
    funcEvaluations(tt::ITensorMPS.AbstractMPS)
 
Number of stored parameters of an MPS.
"""
function funcEvaluations(tt::ITensorMPS.AbstractMPS)::Int
    N_params = 0
    for tensor in tt
        N_params += prod(size(tensor))
    end
    return N_params
end
 
# Loaded after funcEvaluations, in case the conversion routines refer to it at
# load time.
include(joinpath(CODE_DIRECTORY, "TCIAPartMPSConversion.jl"))
 
# ------------------------------------------------------------------------------
# Parameters -- the single source of truth for the whole calculation
# ------------------------------------------------------------------------------
 
# --- Physical -----------------------------------------------------------------
const DIM = 3               # total dimensionality (kx, ky, ν)
const MU = 1.0              # chemical potential
const XI = 1                # ξ = 1 -> fermionic Matsubara frequencies
const BETA_RANGE = [500]    # inverse temperature(s)
 
# --- Numerical ----------------------------------------------------------------
const R = 13                        # qubits per axis -> DIM*R sites in total
const TOL_RANGE = [1e-5]            # interpolation / Fourier / patching tolerance
const N_INITIAL_PIVOTS = 5          # optfirstpivot calls before interpolation
const NUM_RUNS = 1                  # repetitions of the whole calculation
const SEED = 1234                   # RNG seed for the random pivot starts
const UNFOLDING_MOMENTUM = :freqattheend    # layout in (k, ν)
const UNFOLDING_REAL = :freqatthestart      # layout in (r, τ)
 
# Per-patch bond-dimension caps to try. NOTE: the scan runs INSIDE the timed
# region, so a multi-value range inflates `total_time` by the cost of the
# candidates that end up discarded. Use a single value when the number you
# report should mean "the cost of computing the bubble".
const PATCH_MB_RANGE = [185]
 
# Parallelism for the elementwise product: :serial, :threads or :distributed.
const PARALLEL_MODE = :serial
 
# --- Output -------------------------------------------------------------------
const OUTPUT_DIR = joinpath(ENV["WORK"], "Bubble/Matsubara")
const TENSOR_DIR = joinpath(OUTPUT_DIR, "tensors")
const DATA_DIR = joinpath(OUTPUT_DIR, "compparams")
const SAVE_FINAL_TENSOR = true      # serialize Π(q, iν) at the end
const SAVE_INTERMEDIATES = false    # also dump the intermediate tensors
const RECORD_STEP_TIMES = false     # print (never record) a per-step breakdown
 
# --- Warm-up ------------------------------------------------------------------
# Small-R replica of the ENTIRE calculation, run once before timing so nothing
# compiles inside the timer. Keep R_WARM small: it is pure overhead.
const R_WARM = 5
const BETA_WARM = 10
const TOL_WARM = 1e-3
const PATCH_MB_WARM = [16]
 
# ------------------------------------------------------------------------------
# Fourier prefactors
# ------------------------------------------------------------------------------
# Quantics.fouriertransform is unitary: each of the three transforms carries
# N^(-1/2), N = 2^R. The forward prefactor completes the 1/(β N²) of the inverse
# transform (Eq. FTGreensFunc_b of the paper), the backward one gives
# χ0(q, iω) = Σ_r (β/N) Σ_τ e^{...} Π(r, τ).
# [Corrected for the code release (S. Badr, Dec 2026): the version used for
# Fig. 13(a-d, f) had 1/β and β here, so both factors were √N too large and Π(q,
# iω) √N too large; bond dimensions and timings are unaffected. Checked against
# a dense calculation at R = 3.]
 
ft_prefactor(β, R) = 1.0 / (β * sqrt(2.0^R))   # forward:  (k, ν) -> (r, τ)
back_ft_prefactor(β, R) = β * sqrt(2.0^R)      # backward: (r, τ) -> (q, iω)
 
# ------------------------------------------------------------------------------
# The interpolated function
# ------------------------------------------------------------------------------
 
"""
    G_matsubara(kx, ky, ω; μ)
 
Bare Matsubara Green's function of the 2D nearest-neighbour tight-binding
lattice, with the dispersion entering as +2cos(kx) + 2cos(ky).
"""
function G_matsubara(kx, ky, ω; μ=MU)
    return 1 / (im * ω + μ + 2 * cos(kx) + 2 * cos(ky))
end
 
# ------------------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------------------
 
"""
    patch_list(p)
 
Vector of the ProjTensorTrain-like patches of a partitioned object. TCIA's
`PartitionedTensorTrain` exposes them as `.data`, `PartitionedMPS` through
`values`.
"""
function patch_list(p)
    if hasproperty(p, :data) && getfield(p, :data) isa AbstractVector
        return getfield(p, :data)
    else
        return collect(values(p))
    end
end
 
"Total number of stored parameters of a partitioned object."
nparams_patched(p) = sum(funcEvaluations(ptt.data) for ptt in patch_list(p))
 
"Largest bond dimension over all patches."
maxbond_patched(p) = maximum(maximum(TCI.linkdims(ptt.data)) for ptt in patch_list(p))
 
"""
    build_momentum_sites(R)
 
Site indices in the (k, ν) layout: (kx, ky) interleaved, frequency at the end.
Matches the quantics ordering produced by the interpolation.
"""
function build_momentum_sites(R)
    sites_kx = [Index(2, "Qubit,kx=$kx") for kx in 1:R]
    sites_ky = [Index(2, "Qubit,ky=$ky") for ky in 1:R]
    sites_nu = [Index(2, "Qubit,n=$n") for n in 1:R]
    sites_knu = vcat(collect(Iterators.flatten(zip(sites_kx, sites_ky))), sites_nu)
    return (;
        sites_kx,
        sites_ky,
        sites_nu,
        sites_knu,
        sites_knu_vec=[[s] for s in sites_knu],
    )
end
 
"""
    build_real_sites(R)
 
Site indices in the (r, τ) layout: imaginary time first, then (x, y)
interleaved -- the ordering the patching and the elementwise product act on.
"""
function build_real_sites(R)
    sites_x = [Index(2, "Qubit,x=$x") for x in 1:R]
    sites_y = [Index(2, "Qubit,y=$y") for y in 1:R]
    sites_tau = [Index(2, "Qubit,m=$m") for m in 1:R]
    sites_rtau = vcat(sites_tau, collect(Iterators.flatten(zip(sites_x, sites_y))))
    return (;
        sites_x,
        sites_y,
        sites_tau,
        sites_rtau,
        sites_rtau_vec=[[s] for s in sites_rtau],
    )
end
 
# ------------------------------------------------------------------------------
# Quantics interpolation of G(k, iν)
# ------------------------------------------------------------------------------
 
"""
    interpolate_G(R, β, tol; μ, ξ, dim, n_pivots, verbosity)
 
Quantics tensor cross interpolation of `G_matsubara` on the dim*R-qubit grid.
Momentum is discretised on [-π, π)² with the two momentum registers
interleaved; the fermionic Matsubara axis takes the remaining R qubits at the
end.
 
Returns `(tt, mb, nparams)`.
"""
function interpolate_G(
    R, β, tol; μ=MU, ξ=XI, dim=DIM, n_pivots=N_INITIAL_PIVOTS, verbosity=1
)
    x_0 = Float64(pi)
    ν_min = (-2^R + ξ) * pi / β
    ν_max = (2^R + ξ) * pi / β
 
    grid_k = QG.DiscretizedGrid{2}(
        R, (-x_0, -x_0), (x_0, x_0); unfoldingscheme=:interleaved, includeendpoint=false
    )
    grid_freq = QG.DiscretizedGrid{1}(R, (ν_min), (ν_max); includeendpoint=false)
 
    localdims = fill(2, dim * R)
    n_k = (dim - 1) * R
 
    quantics_f =
        x -> G_matsubara(
            QG.quantics_to_origcoord(grid_k, x[1:n_k])...,
            QG.quantics_to_origcoord(grid_freq, x[(n_k + 1):(dim * R)])...;
            μ=μ,
        )
 
    first_pivots = [
        TCI.optfirstpivot(quantics_f, localdims, [rand(1:d) for d in localdims]) for
        _ in 1:n_pivots
    ]
 
    tt, _, _ = TCI.crossinterpolate2(
        ComplexF64,
        quantics_f,
        localdims,
        first_pivots;
        normalizeerror=false,
        tolerance=tol,
        verbosity=verbosity,
    )
 
    return tt, maximum(TCI.linkdims(tt)), funcEvaluations(TCI.TensorTrain(tt))
end
 
# ------------------------------------------------------------------------------
# (k, ν) -> (r, τ)
# ------------------------------------------------------------------------------
 
"""
    fourier_to_real(mps, ftsign, R, β, tol, rsites; ξ, dim)
 
One branch of the (k, ν) -> (r, τ) quantics Fourier transform: kx -> x,
ky -> y, n -> τ, all with `alg = "zipup"` and `cutoff = tol^2`.
 
`ftsign = -1` gives G(r, τ); `ftsign = +1`, with the momentum and frequency
source origins flipped, gives G(-r, -τ).
 
The transform returns each destination register with reversed bit
significance, so the (x, y) tensors are pairwise fused, both blocks reversed,
and the result rearranged onto the imaginary-time-first site ordering.
"""
function fourier_to_real(mps, ftsign, R, β, tol, rsites; ξ=XI, dim=DIM)
    momentum_origin = ftsign < 0 ? -2.0^(R - 1) : 2.0^(R - 1)
    # fermionic source origin (ξ - N)/2 for both signs. [Corrected for the code release: the version used for
    # Fig. 13 flipped it for ftsign = +1, which multiplied G(-r,-τ) by exp(-2πi j/N), j the index of τ.]
    freq_origin = (ξ - 2.0^R) / 2
 
    tmp_x = Quantics.fouriertransform(
        mps;
        sign=ftsign,
        tag="kx",
        sitesdst=rsites.sites_x,
        originsrc=momentum_origin,
        origindst=-2.0^(R - 1),
        cutoff=tol^2,
        alg="zipup",
    )
 
    tmp_y = Quantics.fouriertransform(
        tmp_x;
        sign=ftsign,
        tag="ky",
        sitesdst=rsites.sites_y,
        originsrc=momentum_origin,
        origindst=-2.0^(R - 1),
        cutoff=tol^2,
        alg="zipup",
    )
 
    ft =
        ft_prefactor(β, R) * Quantics.fouriertransform(
            tmp_y;
            sign=ftsign,
            tag="n",
            sitesdst=rsites.sites_tau,
            originsrc=freq_origin,
            origindst=0.0,
            cutoff=tol^2,
            alg="zipup",
        )
 
    # Undo the reversed bit ordering and move τ to the front.
    real_tensors = reverse([ft[2n - 1] * ft[2n] for n in 1:R])
    freq_tensors = reverse([ft[n] for n in ((dim - 1) * R + 1):(dim * R)])
    fused = MPS(vcat(freq_tensors, real_tensors))
 
    return Quantics.rearrange_siteinds(fused, rsites.sites_rtau_vec)
end
 
"""
    greens_real_space(tt, R, β, tol, msites, rsites; ξ, dim)
 
Both Fourier branches. Returns `(G_plus, G_minus)` as MPS in the (r, τ)
layout, i.e. G(r, τ) and G(-r, -τ).
"""
function greens_real_space(tt, R, β, tol, msites, rsites; ξ=XI, dim=DIM)
    tci_mps = MPS(TCI.TensorTrain(tt); sites=msites.sites_knu)
    g_plus = fourier_to_real(tci_mps, -1, R, β, tol, rsites; ξ=ξ, dim=dim)
    g_minus = fourier_to_real(tci_mps, +1, R, β, tol, rsites; ξ=ξ, dim=dim)
    return g_plus, g_minus
end
 
# ------------------------------------------------------------------------------
# Adaptive patching
# ------------------------------------------------------------------------------
 
"""
    patch_real_space(mps, R, tol, patch_mb_range; dim)
 
Adaptive patch interpolation of a real-space MPS. The `PatchOrdering` splits
the real-space qubits `(R+1):(dim*R)` before the imaginary-time qubits `1:R`,
so the partition resolves the spatial structure first.
 
Returns one NamedTuple per requested cap:
`(requested_mb, patched, achieved_mb, n_patches, nparams)`.
"""
function patch_real_space(mps, R, tol, patch_mb_range; dim=DIM)
    pordering = TCIA.PatchOrdering(vcat((R + 1):(dim * R), 1:R))
    projtt = TCIA.ProjTensorTrain(TCI.TensorTrain(mps))
 
    return map(patch_mb_range) do mb
        patched = TCIA.adaptiveinterpolate(
            projtt, pordering; maxbonddim=mb, tolerance=tol, recyclepivots=true
        )
        (
            requested_mb=mb,
            patched=patched,
            achieved_mb=maxbond_patched(patched),
            n_patches=length(patched),
            nparams=nparams_patched(patched),
        )
    end
end
 
"""
    select_patching(candidates, reference_mb)
 
Cheapest candidate (fewest stored parameters) whose patch count stays within
`(reference_mb / achieved_mb)^4`.
 
The patched product costs roughly N_patches * D_patch^4, so a patching only
pays off if the patch count does not eat the gain from the reduced bond
dimension. `reference_mb` is the bond dimension of the UNPATCHED real-space
MPS, i.e. the single-patch baseline.
 
The bound is `<=` rather than `<`: when a cap exceeds the actual bond
dimension the result is a single patch with `achieved_mb == reference_mb`, and
a strict inequality would reject 1 < 1, i.e. reject the baseline against
itself.
 
Falls back to the cheapest candidate overall if none satisfies the bound.
"""
function select_patching(candidates, reference_mb)
    admissible = filter(candidates) do c
        c.n_patches <= (Float64(reference_mb) / Float64(c.achieved_mb))^4
    end
 
    if isempty(admissible)
        @warn "No patching satisfied the N_patches bound; using the cheapest candidate." reference_mb
        admissible = candidates
    end
 
    return admissible[argmin([c.nparams for c in admissible])]
end
 
# ------------------------------------------------------------------------------
# The elementwise product Π(r, τ) = G(r, τ) · G(-r, -τ)
# ------------------------------------------------------------------------------
 
"""
    bubble_real_space(patched_plus, patched_minus, tol, rsites; parallel)
 
Π(r, τ) evaluated patchwise. This is the rank-inflating step and the reason
the two factors were partitioned first.
 
Returns `(bubble_rt, patch_mb, n_patches, nparams)`.
"""
function bubble_real_space(
    patched_plus, patched_minus, tol, rsites; parallel=PARALLEL_MODE
)
    part_plus = PartitionedMPS(patched_plus, rsites.sites_rtau_vec)
    part_minus = PartitionedMPS(patched_minus, rsites.sites_rtau_vec)
 
    bubble_rt = PartitionedMPSs.elemmul(
        part_plus, part_minus; alg="zipup", parallel=parallel, cutoff=tol^2
    )
 
    patch_mb = maximum(PartitionedMPSs.maxbonddim(sub) for sub in values(bubble_rt))
    nparams = sum(funcEvaluations(ptt.data) for ptt in values(bubble_rt))
 
    return bubble_rt, patch_mb, length(bubble_rt), nparams
end
 
# ------------------------------------------------------------------------------
# (r, τ) -> (q, iν)
# ------------------------------------------------------------------------------
 
"""
    bubble_momentum(bubble_rt, R, β, tol, msites; ξ, dim)
 
Π(r, τ) -> Π(q, iν): x -> kx, y -> ky, m -> n with `sign = +1`, then re-fuse
and rearrange back onto the (k, ν) layout.
 
Returns `(final_mps, mb, nparams)`.
"""
function bubble_momentum(bubble_rt, R, β, tol, msites; ξ=XI, dim=DIM)
    prod_mps = MPS(bubble_rt)
 
    back_kx = Quantics.fouriertransform(
        prod_mps;
        sign=1,
        tag="x",
        sitesdst=msites.sites_kx,
        originsrc=-2.0^(R - 1),
        origindst=-2.0^(R - 1),
        cutoff=tol^2,
        alg="zipup",
    )
 
    back_ky = Quantics.fouriertransform(
        back_kx;
        sign=1,
        tag="y",
        sitesdst=msites.sites_ky,
        originsrc=-2.0^(R - 1),
        origindst=-2.0^(R - 1),
        cutoff=tol^2,
        alg="zipup",
    )
 
    back_ft =
        back_ft_prefactor(β, R) * Quantics.fouriertransform(
            back_ky;
            sign=1,
            tag="m",
            sitesdst=msites.sites_nu,
            originsrc=0.0,
            # bosonic destination origin -N/2. [Corrected for the code release: the version used for Fig. 13
            # had the fermionic (ξ - N)/2, i.e. odd multiples of π/β; the revised Fig. 13(e) uses this one.]
            origindst=-2.0^(R - 1),
            cutoff=tol^2,
            alg="zipup",
        )
 
    momentum_tensors = reverse([
        back_ft[n] * back_ft[n + 1] for n in ((dim - 2) * R + 1):2:(dim * R - 1)
    ])
    freq_tensors = reverse([back_ft[n] for n in 1:R])
    fused = MPS(vcat(momentum_tensors, freq_tensors))
    final_mps = Quantics.rearrange_siteinds(fused, msites.sites_knu_vec)
 
    return final_mps, maximum(ITensorMPS.linkdims(final_mps)), funcEvaluations(final_mps)
end
 
# ------------------------------------------------------------------------------
# The full calculation
# ------------------------------------------------------------------------------
 
"""
    run_pipeline(R, β, tol, patch_mb_range; kwargs...)
 
G(k, iν) -> G(r, τ), G(-r, -τ) -> patching -> Π(r, τ) -> Π(q, iν), entirely in
memory. Returns a NamedTuple holding the final Π(q, iν) MPS and the bond
dimensions, patch counts and parameter counts along the way -- but no timings,
since the caller times the whole call.
 
`step_times = true` PRINTS a per-step breakdown for debugging; it is never
written to the CSV, because the point of this script is the total.
"""
function run_pipeline(
    R,
    β,
    tol,
    patch_mb_range;
    μ=MU,
    ξ=XI,
    dim=DIM,
    verbose=true,
    step_times=RECORD_STEP_TIMES,
    save_intermediates=false,
)
    msites = build_momentum_sites(R)
    rsites = build_real_sites(R)
    breakdown = Dict{String,Float64}()
 
    # Optional instrumentation. Uses time_ns directly rather than @elapsed so
    # the returned value stays in scope cleanly.
    function timed(label, f)
        step_times || return f()
        t0 = time_ns()
        out = f()
        dt = (time_ns() - t0) / 1e9
        breakdown[label] = dt
        verbose && println("        [$label] $(round(dt; digits=3)) s")
        return out
    end
 
    # --- G(k, iν) ------------------------------------------------------------
    verbose && println("  [1/5] Interpolating G(k, iν)")
    tt, mb_G, nparams_G = timed(
        "interpolate",
        () -> interpolate_G(R, β, tol; μ=μ, ξ=ξ, dim=dim, verbosity=(verbose ? 1 : 0)),
    )
    verbose && println("        D = $mb_G, params = $nparams_G")
 
    # --- G(r, τ) and G(-r, -τ) -----------------------------------------------
    verbose && println("  [2/5] Fourier transforms -> G(r,τ), G(-r,-τ)")
    g_plus, g_minus = timed(
        "fourier", () -> greens_real_space(tt, R, β, tol, msites, rsites; ξ=ξ, dim=dim)
    )
    mb_plus = ITensorMPS.maxlinkdim(g_plus)
    mb_minus = ITensorMPS.maxlinkdim(g_minus)
    verbose && println("        D_ft = $mb_plus, D_invft = $mb_minus")
 
    # --- Patching both factors -----------------------------------------------
    verbose && println("  [3/5] Patching (caps: $(patch_mb_range))")
    cands_plus = timed(
        "patch_plus", () -> patch_real_space(g_plus, R, tol, patch_mb_range; dim=dim)
    )
    cands_minus = timed(
        "patch_minus", () -> patch_real_space(g_minus, R, tol, patch_mb_range; dim=dim)
    )
 
    best_plus = select_patching(cands_plus, mb_plus)
    best_minus = select_patching(cands_minus, mb_minus)
 
    if verbose
        println(
            "        G(r,τ):   Dpatch = $(best_plus.achieved_mb), " *
            "Npatch = $(best_plus.n_patches)",
        )
        println(
            "        G(-r,-τ): Dpatch = $(best_minus.achieved_mb), " *
            "Npatch = $(best_minus.n_patches)",
        )
    end
 
    # --- Π(r, τ) -------------------------------------------------------------
    verbose && println("  [4/5] Elementwise product -> Π(r, τ)")
    bubble_rt, patch_mb_prod, n_patches_prod, nparams_prod = timed(
        "product",
        () -> bubble_real_space(best_plus.patched, best_minus.patched, tol, rsites),
    )
    verbose && println("        Dpatch = $patch_mb_prod, Npatch = $n_patches_prod")
 
    # --- Π(q, iν) ------------------------------------------------------------
    verbose && println("  [5/5] Back-transform -> Π(q, iν)")
    final_mps, mb_final, nparams_final = timed(
        "back_fourier",
        () -> bubble_momentum(bubble_rt, R, β, tol, msites; ξ=ξ, dim=dim),
    )
    verbose && println("        D = $mb_final, params = $nparams_final")
 
    if save_intermediates
        mkpath(TENSOR_DIR)
        tag = "β_$(β)_μ_$(μ)_R_$(R)_tol_$(tol)"
        for (name, obj) in [
            ("TCI_G_momentum_$(tag)", tt),
            ("G_+_real_$(tag)", g_plus),
            ("G_-_real_$(tag)", g_minus),
            ("patched_G_+_real_$(tag)_patchmb_$(best_plus.achieved_mb)", best_plus.patched),
            (
                "patched_G_-_real_$(tag)_patchmb_$(best_minus.achieved_mb)",
                best_minus.patched,
            ),
            ("patched_prod_real_$(tag)_patchmb_$(patch_mb_prod)", bubble_rt),
        ]
            open(joinpath(TENSOR_DIR, name * ".jls"), "w") do io
                serialize(io, obj)
            end
        end
    end
 
    return (;
        final=final_mps,
        # G(k, iν)
        mb_G=mb_G,
        memory_G=nparams_G,
        # G(r, τ), G(-r, -τ)
        mb_ft=mb_plus,
        mb_invft=mb_minus,
        # patching
        patch_mb_ft=best_plus.achieved_mb,
        patch_mb_invft=best_minus.achieved_mb,
        N_patches_ft=best_plus.n_patches,
        N_patches_invft=best_minus.n_patches,
        memory_patched_ft=best_plus.nparams,
        memory_patched_invft=best_minus.nparams,
        # Π(r, τ)
        patch_mb_prod=patch_mb_prod,
        N_patches_prod=n_patches_prod,
        memory_prod=nparams_prod,
        # Π(q, iν)
        mb_final=mb_final,
        memory_final=nparams_final,
        # debug only, never written to the CSV
        step_breakdown=breakdown,
    )
end
 
# ------------------------------------------------------------------------------
# Warm-up: the whole chain at small R, so nothing compiles inside the timer
# ------------------------------------------------------------------------------
 
println("="^78)
println("Bubble -- warm-up")
println("  R = $R_WARM, β = $BETA_WARM, tol = $TOL_WARM, patch caps = $PATCH_MB_WARM")
println("="^78)
 
Random.seed!(SEED)
run_pipeline(R_WARM, BETA_WARM, TOL_WARM, PATCH_MB_WARM; verbose=true, step_times=false)
 
println("Warm-up completed.\n")
 
# ------------------------------------------------------------------------------
# Timed runs
# ------------------------------------------------------------------------------
 
mkpath(TENSOR_DIR)
mkpath(DATA_DIR)
 
for β in BETA_RANGE, tol in TOL_RANGE
    println("="^78)
    println("Bubble -- production run")
    println("  R = $R, β = $β, μ = $MU, ϵ = $tol")
    println("  Fermionic Matsubara frequencies (ξ = $XI)")
    println("  Layout: $(String(UNFOLDING_MOMENTUM)) -> $(String(UNFOLDING_REAL))")
    println("  Patch bond-dimension caps: $PATCH_MB_RANGE")
    println("  Product: $PARALLEL_MODE, workers: $(nworkers()), threads: $(Threads.nthreads())")
    if length(PATCH_MB_RANGE) > 1
        println(
            "  NOTE: total_time includes the full $(length(PATCH_MB_RANGE))-point " *
            "patch scan.",
        )
    end
    println("="^78)
 
    Random.seed!(SEED)
 
    total_times = Vector{Float64}(undef, NUM_RUNS)
    result = nothing
 
    for run in 1:NUM_RUNS
        NUM_RUNS > 1 && println("\n--- run $run / $NUM_RUNS ---")
 
        # ==================== THE SINGLE TIMED REGION ====================
        t = @elapsed begin
            result = run_pipeline(
                R,
                β,
                tol,
                PATCH_MB_RANGE;
                μ=MU,
                ξ=XI,
                dim=DIM,
                verbose=true,
                step_times=RECORD_STEP_TIMES,
                save_intermediates=SAVE_INTERMEDIATES,
            )
        end
        # =================================================================
 
        total_times[run] = t
        println("  -> run $run total: $(round(t; digits=3)) s")
    end
 
    total_time = sum(total_times) / NUM_RUNS
 
    println("\nFinished. Total time: $(round(total_time; digits=3)) s")
    if NUM_RUNS > 1
        println(
            "  (mean of $NUM_RUNS runs; min $(round(minimum(total_times); digits=3)) s, " *
            "max $(round(maximum(total_times); digits=3)) s)",
        )
    end
    println("Saving data...\n")
 
    data = DataFrame(;
        β=[β],
        μ=[MU],
        R=[R],
        tol=[tol],
        # G(k, iν)
        mb_G=[result.mb_G],
        memory_G=[result.memory_G],
        # G(r, τ), G(-r, -τ)
        mb_ft=[result.mb_ft],
        mb_invft=[result.mb_invft],
        # patching
        patch_mb_ft=[result.patch_mb_ft],
        patch_mb_invft=[result.patch_mb_invft],
        N_patches_ft=[result.N_patches_ft],
        N_patches_invft=[result.N_patches_invft],
        memory_patched_ft=[result.memory_patched_ft],
        memory_patched_invft=[result.memory_patched_invft],
        # Π(r, τ)
        patch_mb_prod=[result.patch_mb_prod],
        N_patches_prod=[result.N_patches_prod],
        memory_prod=[result.memory_prod],
        # Π(q, iν)
        mb_final=[result.mb_final],
        memory_final=[result.memory_final],
        # the one timing that matters
        total_time=[total_time],
        num_runs=[NUM_RUNS],
        parallel=[String(PARALLEL_MODE)],
        N_workers=[nworkers()],
        patch_mb_scan=[join(PATCH_MB_RANGE, ";")],
        unfoldingscheme=[String(UNFOLDING_MOMENTUM)],
    )
 
    csv_path = joinpath(DATA_DIR, "bubble_pipeline_μ_$(MU)_$TIMESTAMP.csv")
    CSV.write(csv_path, data; append=isfile(csv_path), header=!isfile(csv_path))
    println("  timings -> $csv_path")
 
    if SAVE_FINAL_TENSOR
        tensor_path = joinpath(
            TENSOR_DIR,
            "final_G(q,ν)_β_$(β)_μ_$(MU)_R_$(R)_tol_$(tol)_" *
            "unfold_$(String(UNFOLDING_MOMENTUM)).jls",
        )
        open(tensor_path, "w") do io
            serialize(io, result.final)
        end
        println("  Π(q,iν) -> $tensor_path")
    end
 
    println()
end
 
