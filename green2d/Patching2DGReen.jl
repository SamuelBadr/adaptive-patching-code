work_dir = joinpath(ENV["HOME"], "QTCI/MyScripts/Patching")

using Pkg
Pkg.activate(work_dir)
Pkg.instantiate()
Pkg.precompile()

using Dates
now_time = now()
timestamp = Dates.format(now_time, "yyyy-mm-dd_HHMMSS")

code_directory = joinpath(
    ENV["HOME"], "QTCI/MyScripts/GeneralScripts/SimulationFunctions.jl"
)
include(code_directory)
using .SimulationFunctions

using DataFrames
using CSV
using Serialization
using LinearAlgebra
using Random
using Combinatorics

import TensorCrossInterpolation as TCI

Random.seed!(1234)

D = 2
x_0 = Float64(pi)

ω = 0.1
R = 15
num_runs = 1

tol_range = [1e-3]
delta_range = [1e-3]
mb_range = [70]
unfoldingscheme = :interleaved
ordering_mode = :static
L = unfoldingscheme == :interleaved ? 2 * R : R
perm_len = 6
N_permutations = 40
# porderings = [
#     vcat(x, collect((perm_len + 1):L)) for
#     x in Combinatorics.permutations(collect(1:perm_len))
# ]

porderings = [vcat(randperm(perm_len), collect((perm_len + 1):L)) for _ in 1:N_permutations]

# porderings = [randperm(L) for _ in 1:N_permutations]

function reG(kx, ky; ω=1.0, δ=0.1)
    denominator = ω + 2 * cos(kx) + 2 * cos(ky) + im * δ
    return real(1 / denominator)
end

# ========= WARM-UP RUN ==========
# We implement a first warm-up run to avoid including JIT compilation in our measurement

# Select the first set of parameters for warm-up
ω_warm = 1.0
δ_warm = 0.1
R_warm = 4
mb_warm = 70
tol_warm = 0.01

println("Warm-Up Function Parameters: ω = $ω_warm, δ = $δ_warm")
println("Warm-Up Patching Parameters: R = $R_warm, mb = $mb_warm, tol = $tol_warm")

# Perform the warm-up computation
adaptive_func_warm, N_patches_warm, avg_time_warm, N_params_warm = simulationStepPatching(
    Float64,
    R_warm,
    mb_warm,
    tol_warm,
    reG,
    D,
    x_0;
    num_runs=1,
    ω=ω_warm,
    δ=δ_warm,
    recyclepivots=true,
    unfoldingscheme=unfoldingscheme,
    ordering_mode=ordering_mode,
)

println("Warm-Up Run Completed.\n")
# === End of Warm-Up Run ===

for mb in mb_range, tol in tol_range, δ in delta_range, pordering in porderings
    data = DataFrame(;
        ω=Float64[],
        δ=Float64[],
        R=Int[],
        fixed_mb=Int[],
        patch_mb=Int[],
        N_patches=Int[],
        tol=Float64[],
        time=Float64[],
        memory=Int[],
        unfoldingscheme=String[],
        num_runs=Int[],
        pordering=Union{Vector{Int},String}[],
    )

    println("Function Parameters: ω = $ω, δ = $δ")
    println("Patching Parameters: R = $R, mb = $mb, tol = $tol")
    println("Unfoldingscheme: $(String(unfoldingscheme))")
    println("Ordering Mode: $(String(ordering_mode))")
    if ordering_mode == :static
        println("Pordering: $(pordering)")
    end

    adaptive_func, N_patches, avg_time, N_params = simulationStepPatching(
        Float64,
        R,
        mb,
        tol,
        reG,
        D,
        x_0;
        ω=ω,
        δ=δ,
        recyclepivots=true,
        unfoldingscheme=unfoldingscheme,
        num_runs=num_runs,
        pordering=pordering,
        ordering_mode=ordering_mode,
    )

    println("Finished simulation. Saving data...\n")

    patch_mb = maximum([maximum(TCI.linkdims(ptt.data)) for ptt in adaptive_func.data])

    if ordering_mode == :static
        push!(
            data,
            (
                ω=ω,
                δ=δ,
                R=R,
                fixed_mb=mb,
                patch_mb=patch_mb,
                N_patches=round(Int, N_patches),
                tol=tol,
                time=avg_time,
                memory=round(Int, N_params),
                unfoldingscheme=String(unfoldingscheme),
                num_runs=num_runs,
                pordering=pordering,
            ),
        )
    else
        push!(
            data,
            (
                ω=ω,
                δ=δ,
                R=R,
                fixed_mb=mb,
                patch_mb=patch_mb,
                N_patches=round(Int, N_patches),
                tol=tol,
                time=avg_time,
                memory=round(Int, N_params),
                unfoldingscheme=String(unfoldingscheme),
                num_runs=num_runs,
                pordering=String(ordering_mode),
            ),
        )
    end

    directory = joinpath(ENV["WORK"], "Patching/2DGreen/")
    tensor_subdirectory = joinpath(directory, "tensors/")
    data_subdirectory = joinpath(directory, "compparams/")

    if !isdir(dirname(tensor_subdirectory))
        mkpath(dirname(tensor_subdirectory))
    end

    if !isdir(dirname(data_subdirectory))
        mkpath(dirname(data_subdirectory))
    end

    time_file_path = joinpath(data_subdirectory, "patched_real2DGreen_$timestamp.csv")
    CSV.write(
        time_file_path, data; append=isfile(time_file_path), header=!isfile(time_file_path)
    )

    if ordering_mode == :static
        tensor_file_path = joinpath(
            tensor_subdirectory,
            "patched_real2DGreen_ω_$(ω)_δ_$(δ)_R_$(R)_tol_$(tol)_patchmb_$(patch_mb)_unfold_$(String(unfoldingscheme))_pordering_$(pordering).jls",
        )
        open(tensor_file_path, "w") do tensor_file
            serialize(tensor_file, adaptive_func)
        end
    else
        tensor_file_path = joinpath(
            tensor_subdirectory,
            "patched_real2DGreen_ω_$(ω)_δ_$(δ)_R_$(R)_tol_$(tol)_patchmb_$(patch_mb)_unfold_$(String(unfoldingscheme))_pordering_$(ordering_mode).jls",
        )
        open(tensor_file_path, "w") do tensor_file
            serialize(tensor_file, adaptive_func)
        end
    end
end
