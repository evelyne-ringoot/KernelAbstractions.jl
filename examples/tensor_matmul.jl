using KernelAbstractions, Test
using KernelAbstractions: mxu_config, mxu_shapes, mxu_shape, mxu_width, mxu_blocks, mxu_fill,
    mxu_load_a, mxu_load_b, mxu_muladd, mxu_store!, mxu_muladd!
include(joinpath(dirname(pathof(KernelAbstractions)), "../examples/utils.jl")) # Load backend

# Matrix multiplication on the matrix-multiply units (MXUs) of the device, such as NVIDIA's
# tensor cores, and in software where it has none. An MXU is `mxu_width(cfg)` work-items,
# which together multiply an `M×K` block of `A` with a `K×N` block of `B`.
@kernel function tensor_matmul_kernel!(C, @Const(A), @Const(B), cfg)
    # `@uniform`: all work-items of an MXU execute it
    @uniform for (i, j) in mxu_blocks(cfg, C)   # the blocks of `C` of this MXU
        c = mxu_fill(cfg, 0)
        # the elements beyond the size of a matrix are zero, and are not stored
        for k in 1:mxu_shape(cfg)[3]:size(A, 2)
            c = mxu_muladd(cfg, mxu_load_a(cfg, A, i, k), mxu_load_b(cfg, B, k, j), c)
        end
        mxu_store!(cfg, C, i, j, c)
    end
end

# The shortest form: `mxu_muladd!` is that loop for a block, and adds the product to `C`
@kernel function tensor_muladd_kernel!(C, @Const(A), @Const(B), cfg)
    @uniform for (i, j) in mxu_blocks(cfg, C)
        mxu_muladd!(cfg, C, A, B, i, j)
    end
end

# `C = A * B` with blocks of `factor` instructions, by default with the fastest launch: an
# MXU per block of `C` (with `kernel! = tensor_muladd_kernel!`: `C += A * B`)
function tensor_matmul!(
        C, A, B; kernel! = tensor_matmul_kernel!, factor = (1, 1), ndrange = nothing,
        workgroupsize = nothing
    )
    # the MXU functions take any sizes: what is missing of a matrix counts as zeros
    @assert size(C) == (size(A, 1), size(B, 2)) && size(A, 2) == size(B, 1)
    backend = get_backend(C)
    # device instructions, else software, of which a message tells once
    cfg = mxu_config(backend, eltype(A), eltype(C); factor)
    M, N, _ = mxu_shape(cfg)
    blocks = cld(size(C, 1), M) * cld(size(C, 2), N)
    ndrange = something(ndrange, blocks * mxu_width(cfg))
    kernel!(backend)(C, A, B, cfg; ndrange, workgroupsize)
    KernelAbstractions.synchronize(backend)
    return C
end

# `Float16` where the device has instructions for it, `Float32` otherwise
T = isempty(mxu_shapes(backend, Float16, Float32)) ? Float32 : Float16
a, b = rand(T, 1000, 500), rand(T, 500, 2000)
A = copyto!(allocate(backend, T, size(a)), a)
B = copyto!(allocate(backend, T, size(b)), b)
C = allocate(backend, Float32, size(a, 1), size(b, 2))
product = Float32.(a) * Float32.(b)

# one instruction per block
@test Array(tensor_matmul!(fill!(C, 0), A, B)) ≈ product
# 2×4 instructions per block share their operands, which can be faster: measure it
@test Array(tensor_matmul!(fill!(C, 0), A, B; factor = (2, 4))) ≈ product
@test Array(tensor_matmul!(fill!(C, 0), A, B; kernel! = tensor_muladd_kernel!)) ≈ product
# Any launch computes the same: its workgroups are padded to whole MXUs, of which a warning
# tells. With fewer MXUs than blocks, as here, it is only slower.
@test Array(tensor_matmul!(fill!(C, 0), A, B; ndrange = 1000, workgroupsize = 100)) ≈ product
