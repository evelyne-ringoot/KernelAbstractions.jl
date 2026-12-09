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
using KernelAbstractions, LinearAlgebra
using KernelAbstractions: MXUConfig, mxu_config, mxu_shapes, mxu_shape, mxu_width, mxu_blocks,
    mxu_fill, mxu_load_a, mxu_load_b, mxu_muladd, mxu_store!
import KernelAbstractions.KernelInterface as KI
const backend = include_string(Main, get(ARGS, 1, "CPU()"))

# the kernels of the examples, without their launches and the packages these need
for example in ("matmul.jl", "performant_matmul.jl", "tensor_matmul.jl")
    for ex in Meta.parseall(read(joinpath(@__DIR__, example), String)).args
        ex isa Expr && (ex.head in (:function, :const) || ex.args[1] === Symbol("@kernel")) && eval(ex)
    end
end

function shared_matmul!(C, A, B)
    workgroupsize, numgroups = (TILE_DIM, TILE_DIM), cld.(size(C), TILE_DIM)
    return KI.@launch backend workgroupsize numgroups coalesced_matmul_kernel!(
        C, A, B, size(C, 1), size(A, 2), size(C, 2), Val(TILE_DIM)
    )
end

# with an MXU per block of `C`
function mxu_matmul!(C, A, B, cfg)
    blocks = prod(cld.(size(C), mxu_shape(cfg)[1:2]))
    return tensor_matmul_kernel!(backend)(C, A, B, cfg; ndrange = blocks * mxu_width(cfg))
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
    run!(C, A, B)
    Array(C) == Float64.(Array(A)) * Float64.(Array(B)) || return 0
    C, A, B = operands(TA, TC, n)
    run!(C, A, B)
    times = Float64[]
    while length(times) < 5 || sum(times) < 2
        push!(times, @elapsed run!(C, A, B))
    end
    rate = round(2.0e-9 * n^3 / minimum(times); sigdigits = 3)
    return rate < 100 ? rate : Int(rate)
end

# `BFloat16` is among the element types if BFloat16s.jl is loaded, as it is with CUDA.jl
bfloat16s = Base.PkgId(Base.UUID("ab4f0b2a-ad5b-11e8-123f-65d77653426b"), "BFloat16s")
bfloat16 = haskey(Base.loaded_modules, bfloat16s) ? ((Base.loaded_modules[bfloat16s].BFloat16, Float32),) : ()
const TYPES = ((Float32, Float32), (Float16, Float32), (Float16, Float16), bfloat16..., (Int8, Int32), (UInt8, Int32), (Float64, Float64))
n = parse(Int, get(ARGS, 2, backend isa POCLBackend ? "1024" : "4096"))

KernelAbstractions.versioninfo(backend)
used = any(types -> !isempty(mxu_shapes(backend, types...)), TYPES)
println("\nMXU instructions of this device are used: ", used ? "yes" : "no, the MXU functions compute in software")
println(
    "\nJulia $VERSION, $(nameof(typeof(backend))), host CPU $(Sys.cpu_info()[1].model), $(Threads.nthreads()) Julia threads, ",
    "$(BLAS.get_num_threads()) threads of $(join(basename.(getfield.(BLAS.get_config().loaded_libs, :libname)), ", "))"
)
println("$n×$n matrices, GFLOP/s (0: wrong result)\n")
println("| `A`, `B` → `C` | kernel | GFLOP/s |\n| --- | --- | --- |")
for (TA, TC) in TYPES
    instructions = !isempty(mxu_shapes(backend, TA, TC))
    instructions || TA === Float32 || continue
    row(kernel, result) = println("| `$(nameof(TA))` → `$TC` | $kernel | $result |")
    mxu(cfg) = gflops((C, A, B) -> mxu_matmul!(C, A, B, cfg), TA, TC, n)
    row("matmul.jl", gflops(matmul!, TA, TC, n))
    row("performant_matmul.jl", gflops(shared_matmul!, TA, TC, n))
    row("`LinearAlgebra.mul!`", gflops(mul!, TA, TC, n))
    cfg = mxu_config(backend, TA, TC)
    row("MXU, default blocks " * join(mxu_shape(cfg), "×") * (instructions ? "" : ", in software"), mxu(cfg))
    instructions || continue
    # blocks of several instructions: which `factor` is fastest depends on the device
    best, factor = maximum(factor -> (mxu(mxu_config(backend, TA, TC; factor)), factor), ((2, 4), (4, 4), (4, 8), (8, 8)))
    row("MXU, best `factor`", "$best with $factor")
    row("MXU, blocks 32×32×16 in software", mxu(MXUConfig{32, 32, 16, TA, TC, mxu_width(cfg), Nothing}()))
end
