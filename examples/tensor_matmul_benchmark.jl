# EXCLUDE FROM TESTING
# The speed of matrix multiplication with the MXU functions (tensor_matmul.jl), next to the
# kernels of matmul.jl and performant_matmul.jl and to `LinearAlgebra.mul!`, which is the
# library of the vendor for the element types that the package of the backend has it for,
# as a table to compare devices:
#
#     julia examples/tensor_matmul_benchmark.jl ["using CUDA; CUDABackend()" [n]]
#
# multiplies `n×n` matrices on the backend that the expression gives (by default `CPU()`),
# for `Float32` and every pair of element types that the device has MXU instructions for.
#
# Note for agents comparing timings: on the Max 1550, a kernel's time depends on which kernels
# ran before it in the same process, not on where its arrays lie. At 4096² with 128 registers,
# workgroup (16, 16), tile (128, 128) and factor (4, 2) at step 32 took 4.7 ms first or after the
# same tile at step 16, and 3.4 ms after the default tile at step 32 or the same tile at step 64
# (2026-12-23). Compare only timings with the same history,
# for example each configuration in a fresh process or after the same preceding kernels. There
# is no confirmed reason.
#
# The seeded FP16 → FP32 comparison requires CUDACore and cuBLAS in the active environment.
# The PR draft lists the launch parameters of each tested GPU. Optional arguments select matrix sizes.
#
#     julia --project=/path/to/cuda-env examples/tensor_matmul_benchmark.jl dense
#     julia --project=/path/to/cuda-env examples/tensor_matmul_benchmark.jl dense 512 4096
using KernelAbstractions, LinearAlgebra
using KernelAbstractions: mxu_load!, mxu_muladd!, mxu_store!
import KernelAbstractions.KernelInterface as KI
const dense_mode = get(ARGS, 1, "") == "dense"
const backend = if dense_mode
    import CUDACore, cuBLAS
    using Random: MersenneTwister, randperm
    CUDACore.CUDABackend()
else
    include_string(Main, get(ARGS, 1, "CPU()"))
end
const MXU_GROUPSIZE = (16, 16)

# the kernels of the examples, without their launches and the packages these need
for example in ("matmul.jl", "performant_matmul.jl", "tensor_matmul.jl")
    source = read(joinpath(@__DIR__, example), String)
    if dense_mode && example == "performant_matmul.jl"
        # The previous KA kernel adds the FP32 seed in its final store.
        store = "@inbounds output[I, J] = outval"
        @assert count(store, source) == 1
        source = replace(source, store => "@inbounds output[I, J] += outval")
    end
    for ex in Meta.parseall(source).args
        ex isa Expr && (ex.head in (:function, :const) || ex.args[1] === Symbol("@kernel")) && eval(ex)
    end
end

include("tensor_matmul_optimized.jl")

# The step this benchmark passes for an n×n product, chosen from the instruction the backend
# selects: one for the whole workgroup, register fragments, or none (software). Register
# fragments take the shorter step from 2048² up.
function matmul_step(TA, TC, n)
    tile = matmul_tile(n, n, n)
    width = KI.supports_subgroups(backend) ? KI.sub_group_size(backend) : 32
    # Ask about the step a whole-workgroup instruction would get: its panels must fit.
    native = tile_shape(tile) == (128, 256) ? 64 : 128
    config = KernelAbstractions.MXUConfig{tile_shape(tile)..., native, TA, TC, width}
    instruction = KernelAbstractions.mxu_instruction(backend, config, Val(prod(MXU_GROUPSIZE)), 1)
    isnothing(instruction) && return 4
    whole = !(instruction <: KernelAbstractions.MXUConfig)
    return whole ? native : n >= 2048 ? 16 : 32
end

function shared_matmul!(C, A, B)
    workgroupsize, numgroups = (TILE_DIM, TILE_DIM), cld.(size(C), TILE_DIM)
    return KI.@launch backend workgroupsize numgroups coalesced_matmul_kernel!(
        C, A, B, size(C, 1), size(A, 2), size(C, 2), Val(TILE_DIM)
    )
end

function mxu_matmul!(C, A, B, factor)
    ndrange = MXU_GROUPSIZE .* cld.(size(C), 64)
    return tiled_muladd!(backend, MXU_GROUPSIZE)(C, A, B, Val(factor); ndrange)
end

# `C`, `A` and `B` for an `n×n` product that is exact in every element type and order
function operands(TA, TC, n)
    A, B = map(1:2) do _
        copyto!(allocate(backend, TA, n, n), TA.(rand(TA <: Unsigned ? (0.0:1.0) : (-1.0:1.0), n, n)))
    end
    return allocate(backend, TC, n, n), A, B
end

# The GFLOP/s of `matmul!(C, A, B)` for `n×n` matrices, to 3 digits: the best launch of at
# least 5, and of 2 seconds, after a first one. 0 if it doesn't compute a small product,
# which isn't whole blocks, exactly.
function gflops(matmul!, TA, TC, n)
    run!(C, A, B) = (matmul!(C, A, B); KernelAbstractions.synchronize(backend))
    C, A, B = operands(TA, TC, 70)
    fill!(C, zero(TC))
    run!(C, A, B)
    Array(C) == Float64.(Array(A)) * Float64.(Array(B)) || return 0
    C, A, B = operands(TA, TC, n)
    fill!(C, zero(TC))
    run!(C, A, B)
    times = Float64[]
    while length(times) < 5 || sum(times) < 2
        fill!(C, zero(TC))
        synchronize(backend)
        push!(times, @elapsed run!(C, A, B))
    end
    rate = round(2.0e-9 * n^3 / minimum(times); sigdigits = 3)
    return rate < 100 ? rate : Int(rate)
end

"""Check every seeded product and return 17 synchronized timings in nanoseconds per method after five warmups."""
function dense_timings(n)
    n > 0 || throw(ArgumentError("matrix size must be positive"))
    rng = MersenneTwister(714026 + n)
    a, b = ntuple(_ -> Float16.(rand(rng, Int8(-2):Int8(2), n, n)), 2)
    c = Float32.(rand(rng, Int8(-4):Int8(4), n, n))
    expected = Float32.(a) * Float32.(b) .+ c
    result = similar(expected)
    A, B, C, seed = map(CUDACore.CuArray, (a, b, c, c))
    step = matmul_step(Float16, Float32, n)
    methods = (
        resident = () -> optimized_matmul!(backend, C, A, B; step),
        scalar = () -> shared_matmul!(C, A, B),
        cuBLAS = () -> cuBLAS.gemm!('N', 'N', 1.0f0, A, B, 1.0f0, C; compute_type = Float32),
    )
    samples = map(_ -> Vector{UInt64}(undef, 17), methods)
    for trial in 1:22, j in randperm(MersenneTwister(72992 + trial), length(methods))
        launch = methods[j]
        copyto!(C, seed)
        synchronize(backend)
        start = time_ns()
        launch()
        synchronize(backend)
        elapsed = time_ns() - start
        copyto!(result, C)
        @assert result == expected (n, keys(methods)[j], trial)
        trial > 5 && (samples[j][trial - 5] = elapsed)
    end
    return samples
end

if abspath(PROGRAM_FILE) == @__FILE__
    if dense_mode
        sizes = length(ARGS) > 1 ? parse.(Int, ARGS[2:end]) : (512, 1024, 1031, 2048, 4096)
        BLAS.set_num_threads(1)
        println(CUDACore.name(CUDACore.device()), ", Julia ", VERSION, ", cuBLAS ", cuBLAS.version())
        println("| Matrix | Output tile | Factor | cuBLAS (µs) | Previous KA (µs) | Resident MXU (µs) |")
        println("| --- | --- | --- | ---: | ---: | ---: |")
        for n in sizes
            tile = matmul_tile(n, n, n)
            times = map(t -> round(minimum(t) / 1000; digits = 3), dense_timings(n))
            println("| $n×$n | $tile | $(tile_factor(tile)) | $(times.cuBLAS) | $(times.scalar) | $(times.resident) |")
        end
    else
        # `BFloat16` is among the element types if BFloat16s.jl is loaded, as it is with CUDA.jl
        bfloat16s = Base.PkgId(Base.UUID("ab4f0b2a-ad5b-11e8-123f-65d77653426b"), "BFloat16s")
        bfloat16 = haskey(Base.loaded_modules, bfloat16s) ? ((Base.loaded_modules[bfloat16s].BFloat16, Float32),) : ()
        const TYPES = ((Float32, Float32), (Float16, Float32), (Float16, Float16), bfloat16..., (Int8, Int32), (UInt8, Int32), (Float64, Float64))
        n = parse(Int, get(ARGS, 2, backend isa POCLBackend ? "1024" : "4096"))

        KernelAbstractions.versioninfo(backend)
        println(
            "\nJulia $VERSION, $(nameof(typeof(backend))), host CPU $(Sys.cpu_info()[1].model), $(Threads.nthreads()) Julia threads, ",
            "$(BLAS.get_num_threads()) threads of $(join(basename.(getfield.(BLAS.get_config().loaded_libs, :libname)), ", "))"
        )
        println("$n×$n matrices, GFLOP/s (0: wrong result)\n")
        println("| `A`, `B` → `C` | kernel | GFLOP/s |\n| --- | --- | --- |")
        for (TA, TC) in TYPES
            width = KI.supports_subgroups(backend) ? KI.sub_group_size(backend) : 32
            tile = KernelAbstractions.MXUConfig{64, 64, 64, TA, TC, width}
            instruction = KernelAbstractions.mxu_instruction(backend, tile, Val(prod(MXU_GROUPSIZE)), 1)
            mode = if isnothing(instruction)
                :software
            elseif instruction <: KernelAbstractions.MXUConfig
                :register
            else
                :workgroup
            end
            mode === :software && TA !== Float32 && continue
            row(kernel, result) = println("| `$(nameof(TA))` → `$TC` | $kernel | $result |")
            mxu(factor) = gflops((C, A, B) -> mxu_matmul!(C, A, B, factor), TA, TC, n)
            row("matmul.jl", gflops(matmul!, TA, TC, n))
            row("performant_matmul.jl", gflops(shared_matmul!, TA, TC, n))
            row("`LinearAlgebra.mul!`", gflops(mul!, TA, TC, n))
            row("MXU, 64×64×8 workgroup tile ($mode)", mxu(()))
            step = matmul_step(TA, TC, n)
            row("MXU, resident C", gflops((C, A, B) -> optimized_matmul!(backend, C, A, B; step), TA, TC, n))
            mode === :register || continue
            best, factor = maximum(f -> (mxu(f), f), ((1, 2), (2, 2), (2, 4), (4, 4)))
            row("MXU, best factor", "$best with $factor")
        end
    end
end
