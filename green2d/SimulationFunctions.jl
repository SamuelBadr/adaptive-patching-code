module SimulationFunctions

import TCIAlgorithms as TCIA
import QuanticsGrids as QG
import TensorCrossInterpolation as TCI
import ITensorMPS: ITensorMPS

using Base.Threads
using DataFrames
using Printf

export simulationStepPatching, simulationStepTCI, funcEvaluations, alternate_odd_even

function simulationStepPatching(
    ::Type{T},
    R::Int,
    mb::Int,
    tol::Float64,
    f::Function,
    D::Int,
    x_0;
    num_runs::Int=1,
    unfoldingscheme=:fused,
    recyclepivots::Bool=false,
    pordering=Int[],
    ordering_mode::Symbol=:static,
    initialpoints=Vector{Any}[],
    step=1,
    N_initial_pivots=5,

    verbosity=0,
    kwargs...,
) where {T}

    # Preallocate a vector to store elapsed times
    elapsed_times = Vector{Float64}(undef, num_runs)
    N_params_vec = Vector{Int}(undef, num_runs)

    adaptive_funcs = Vector{Any}(undef, num_runs)
    n_patches_vec = Vector{Int}(undef, num_runs)

    if unfoldingscheme == :fused
        if isempty(pordering)
            patch_ordering = TCIA.PatchOrdering(collect(1:R))
        else
            patch_ordering = TCIA.PatchOrdering(pordering)
        end
        local_dims = fill(2^D, R)
    elseif unfoldingscheme == :interleaved
        if isempty(pordering)
            patch_ordering = TCIA.PatchOrdering(collect(1:(D * R)))
        else
            patch_ordering = TCIA.PatchOrdering(pordering)
        end
        local_dims = fill(2, D * R)
    end

    # Set up grid and local dimensions
    if x_0[1] isa Integer
        grid = QG.InherentDiscreteGrid{D}(
            R, Tuple(x_0); step=step, unfoldingscheme=unfoldingscheme
        )
    elseif x_0[1] isa AbstractFloat
        grid = QG.DiscretizedGrid{D}(
            R, Tuple(fill(-x_0, D)), Tuple(fill(x_0, D)); unfoldingscheme=unfoldingscheme
        )
    else
        error("Type of $x_0 not compatible with the grid.")
    end

    quantics_f = x -> f(QG.quantics_to_origcoord(grid, x)...; kwargs...)

    if isempty(initialpoints)
        first_pivots = [
            TCI.optfirstpivot(quantics_f, local_dims, [rand(1:d) for d in local_dims]) for
            _ in 1:N_initial_pivots
        ]
    else
        first_pivots = [
            QG.origcoord_to_quantics(grid, Tuple(point)) for point in initialpoints
        ]
    end

    patch_creator = TCIA.TCI2PatchCreator(
        T,
        TCIA.makeprojectable(T, quantics_f, local_dims),
        local_dims;
        maxbonddim=mb,
        tolerance=tol,
        verbosity=0,
        ntry=5,
        recyclepivots=recyclepivots,
        initialpivots=first_pivots,
        ordering_mode=ordering_mode,
    )

    for run in 1:num_runs
        t = @elapsed begin
            # Each thread gets its own adaptive_func
            adaptive_funcs[run] = TCIA.adaptiveinterpolate(
                patch_creator, patch_ordering; verbosity=verbosity
            )
        end

        n_patches_vec[run] = length(adaptive_funcs[run])
        elapsed_times[run] = t
        N_params_vec[run] = sum([
            funcEvaluations(ptt.data) for ptt in adaptive_funcs[run].data
        ])
    end

    avg_time = sum(elapsed_times) / num_runs
    n_patches = sum(n_patches_vec) / num_runs
    N_params = sum(N_params_vec) / num_runs

    return adaptive_funcs[end], n_patches, avg_time, N_params
end

function simulationStepTCI(
    ::Type{T},
    R::Int,
    tol::Float64,
    f::Function,
    D::Int,
    x_0;
    num_runs::Int=1,
    unfoldingscheme=:fused,
    initialpoints=Vector{Any}[],
    ext_quantics_func::Union{Nothing,Function}=nothing,
    step=1,
    N_initial_pivots=5,
    verbosity=0,
    kwargs...,
) where {T}
    # Preallocate a vectoreach run
    elapsed_times = Vector{Float64}(undef, num_runs)
    N_params_vec = Vector{Int}(undef, num_runs)
    TCI_tensors = Vector{Any}(undef, num_runs)

    if ext_quantics_func !== nothing
        quantics_f = x -> ext_quantics_func(x; kwargs...)
        local_dims = fill(2, D * R)
    else
        if unfoldingscheme == :fused
            local_dims = fill(2^D, R)
        elseif unfoldingscheme == :interleaved
            local_dims = fill(2, D * R)
        end

        # Set up grid and local dimensions
        if x_0[1] isa Integer
            grid = QG.InherentDiscreteGrid{D}(
                R, Tuple(x_0); step=step, unfoldingscheme=unfoldingscheme
            )
        elseif x_0[1] isa AbstractFloat
            grid = QG.DiscretizedGrid{D}(
                R,
                Tuple(fill(-x_0, D)),
                Tuple(fill(x_0, D));
                unfoldingscheme=unfoldingscheme,
            )
        else
            error("Type of $x_0 not compatible with the grid.")
        end
        quantics_f = x -> f(QG.quantics_to_origcoord(grid, x)...; kwargs...)
    end

    # Compute the first pivot and then the TCI interpolation
    first_pivots = []
    if isempty(initialpoints)
        first_pivots = [
            TCI.optfirstpivot(quantics_f, local_dims, [rand(1:d) for d in local_dims]) for
            _ in 1:N_initial_pivots
        ]
    elseif ext_quantics_func === nothing
        first_pivots = [
            QG.origcoord_to_quantics(grid, Tuple(point)) for point in initialpoints
        ]
    else
        println("Initialpoints considered as pivots")
        first_pivots = initialpoints
    end

    for run in 1:num_runs
        t = @elapsed begin
            TCI_tensors[run], _, _ = TCI.crossinterpolate2(
                T,
                quantics_f,
                local_dims,
                first_pivots;
                normalizeerror=false,
                tolerance=tol,
                verbosity=verbosity,
            )
        end

        # Store the results in the arrays at the index corresponding to this run
        elapsed_times[run] = t
        N_params_vec[run] = funcEvaluations(TCI.TensorTrain(TCI_tensors[run]))
    end

    # Compute the average elapsed time
    avg_time = sum(elapsed_times) / num_runs
    N_params = sum(N_params_vec) / num_runs

    # Choose which run's results to return. For example, return the result from the last run:
    return TCI_tensors[end], avg_time, N_params
end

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
        for (i, tensor) in enumerate(tt.sitetensors)
            N_evaluations += prod(size(tensor))
        end
    end
    return N_evaluations
end

function funcEvaluations(tt::ITensorMPS.AbstractMPS)::Int
    N_params = 0
    
    for tensor in tt
        N_params += prod(size(tensor))
    end

    return N_params
end

function simulationStepAdaptiveMul(
    R::Int,
    mb::Int,
    tol::Float64,
    f::Function,
    g::Function,
    D::Int,
    d::Int,
    x_0::Real;
    num_runs=1,
    kwargs...,
)
    # Preallocate a vector to store elapsed times for each run
    elapsed_times = Vector{Float64}(undef, num_runs)

    # Preallocate arrays to store each run's results
    adaptive_products = Vector{Any}(undef, num_runs)
    N_patches_array = Vector{Int}(undef, num_runs)

    @threads for run in 1:num_runs
        t = @elapsed begin
            # Patch creation ordering
            patch_ordering = TCIA.PatchOrdering(collect(1:R))

            # Local dimensions (fused)
            local_dims = fill(2^D, R)

            # Discretized D grid
            grid = QG.DiscretizedGrid{D}(R, Tuple(fill(-x_0, D)), Tuple(fill(x_0, D)))

            # Define quantics functions for f and g
            quantics_f = x -> f(QG.quantics_to_origcoord(grid, x)...; kwargs...)
            quantics_g = x -> g(QG.quantics_to_origcoord(grid, x)...; kwargs...)

            # Setting patches parameters for f and g
            patch_creator_f = TCIA.TCI2PatchCreator(
                Float64,
                TCIA.makeprojectable(Float64, quantics_f, local_dims),
                local_dims;
                maxbonddim=mb,
                tolerance=tol,
                verbosity=0,
                ntry=5,
            )

            patch_creator_g = TCIA.TCI2PatchCreator(
                Float64,
                TCIA.makeprojectable(Float64, quantics_g, local_dims),
                local_dims;
                maxbonddim=mb,
                tolerance=tol,
                verbosity=0,
                ntry=5,
            )

            # Compute patched representations
            adaptive_f = TCIA.adaptiveinterpolate(
                patch_creator_f, patch_ordering; verbosity=2
            )
            adaptive_g = TCIA.adaptiveinterpolate(
                patch_creator_g, patch_ordering; verbosity=2
            )

            # Adaptive matrix multiplication (integration) of the 2 patched functions:
            # We reshape each adaptive result so that for each of the R patches we have matrices
            # with dimensions compatible with the multiplication.
            local_product = TCIA.adaptivematmul(
                reshape(adaptive_f, [[2^(D - d), 2^d] for _ in 1:R]),
                reshape(adaptive_g, [[2^d, 2^(D - d)] for _ in 1:R]),
                patch_ordering;
                tolerance=tol,
                maxbonddim=mb,
            )

            local_N_patches = length(local_product)

            # Store the results for this run
            adaptive_products[run] = local_product
            N_patches_array[run] = local_N_patches
        end
        elapsed_times[run] = t
    end

    # Compute average elapsed time over all runs
    avg_time = sum(elapsed_times) / num_runs

    # Choose which run's result to return (here, the last run)
    return adaptive_products[end], N_patches_array[end], avg_time
end

function simulationStepLazyMul(
    R::Int,
    tol::Float64,
    f::Function,
    g::Function,
    D::Int,
    d::Int,
    x_0::Real;
    num_runs::Int=1,
    kwargs...,
)
    # Preallocate a vector to store elapsed times for each run
    elapsed_times = Vector{Float64}(undef, num_runs)

    # Preallocate an array to store each run's product result
    TCI_prods = Vector{Any}(undef, num_runs)

    @threads for run in 1:num_runs
        t = @elapsed begin
            # Local dimension (fused)
            local_dims = fill(2^D, R)

            # Discretized D grid
            grid = QG.DiscretizedGrid{D}(R, Tuple(fill(-x_0, D)), Tuple(fill(x_0, D)))

            # Define quantics functions for f and g
            quantics_f = x -> f(QG.quantics_to_origcoord(grid, x)...; kwargs...)
            quantics_g = x -> g(QG.quantics_to_origcoord(grid, x)...; kwargs...)

            # Initial pivot (for both)
            first_pivot = fill(2, R)

            # Compute the TCI interpolation for f and g separately
            TCI_tensor_f, _, _ = TCI.crossinterpolate2(
                Float64,
                quantics_f,
                local_dims,
                [first_pivot];
                tolerance=tol,
                normalizeerror=false,
            )
            TCI_tensor_g, _, _ = TCI.crossinterpolate2(
                Float64,
                quantics_g,
                local_dims,
                [first_pivot];
                tolerance=tol,
                normalizeerror=false,
            )

            # Project the tensor trains to obtain compatible matrices
            proj_TCI_tens_f = TCIA.ProjTensorTrain(
                TCI.TensorTrain(TCI_tensor_f), [[2^(D - d), 2^d] for _ in 1:R]
            )
            proj_TCI_tens_g = TCIA.ProjTensorTrain(
                TCI.TensorTrain(TCI_tensor_g), [[2^d, 2^(D - d)] for _ in 1:R]
            )

            # Perform the lazy matrix multiplication (integration)
            TCI_mul = TCIA.LazyMatrixMul(proj_TCI_tens_f, proj_TCI_tens_g)
            local_prod = TCIA.approxtt(TCI_mul; tol=tol)

            # Store the result for this run
            TCI_prods[run] = local_prod
        end
        elapsed_times[run] = t
    end

    # Compute the average elapsed time over all runs
    avg_time = sum(elapsed_times) / num_runs

    # Choose which run's result to return (here, the result from the last run)
    return TCI_prods[end], avg_time
end

function alternate_odd_even(N::Int, n::Int)
    # Gather all odds and all evens between 1 and N
    odds = collect(1:2:N)
    evens = collect(2:2:N)

    result = Int[]
    odd_idx = 1
    even_idx = 1

    # We'll alternate blocks: odds, evens, odds, evens, ...
    # i is our block counter (even i => odds block, odd i => evens block)
    i = 0
    while odd_idx <= length(odds) || even_idx <= length(evens)
        if i % 2 == 0
            # Take up to n odds if we have any left
            if odd_idx <= length(odds)
                end_idx = min(odd_idx + n - 1, length(odds))
                append!(result, odds[odd_idx:end_idx])
                odd_idx = end_idx + 1
            end
        else
            # Take up to n evens if we have any left
            if even_idx <= length(evens)
                end_idx = min(even_idx + n - 1, length(evens))
                append!(result, evens[even_idx:end_idx])
                even_idx = end_idx + 1
            end
        end
        i += 1
    end

    return result
end

end #module
