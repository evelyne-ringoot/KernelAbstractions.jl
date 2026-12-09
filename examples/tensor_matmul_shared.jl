using KernelAbstractions, Test
using KernelAbstractions: mxu_config, mxu_shapes, mxu_shape, mxu_width, mxu_blocks, mxu_fill,
    mxu_load_a, mxu_load_b, mxu_muladd, mxu_store!, mxu_copyto!, mxu_localmem
include(joinpath(dirname(pathof(KernelAbstractions)), "../examples/utils.jl")) # Load backend

# As tensor_matmul.jl, but the blocks of `A` and `C` pass through the shared memory of the
# workgroup.
@kernel function tensor_matmul_shared_kernel!(C, @Const(A), @Const(B), cfg)
    @uniform M, N, K = mxu_shape(cfg)
    # shared memory for a block of `A` and one of `C` per MXU of the workgroup, for which
    # the size of the workgroups has to be static
    @uniform mxus = cld(prod(@groupsize()), mxu_width(cfg))
    as = @localmem eltype(A) (M, K, mxus)
    results = @localmem eltype(C) (M, N, mxus)
    @uniform a, result = mxu_localmem(cfg, as), mxu_localmem(cfg, results)   # those of this MXU
    for (i, j) in mxu_blocks(cfg, C)
        @uniform c = mxu_fill(cfg, 0)
        for k in 1:K:size(A, 2)
            # 1. the work-items copy a block of `A` to shared memory
            @uniform mxu_copyto!(cfg, a, A, i, k)
            @synchronize()
            # 2. the MXU loads it from there, and multiplies it with a block of `B`
            @uniform c = mxu_muladd(cfg, mxu_load_a(cfg, a, 1, 1), mxu_load_b(cfg, B, k, j), c)
            @synchronize()
        end
        # 3. and the way back: the MXU stores its block of `C` to shared memory, and the
        #    work-items copy it to the matrix
        @uniform mxu_store!(cfg, result, 1, 1, c)
        @synchronize()
        @uniform mxu_copyto!(cfg, C, i, j, result)
        @synchronize()
    end
end

# `C = A * B` with workgroups of `mxus` MXUs, and an MXU per block of `C`. This shows where
# the elements of a block can come from and go to, not a faster way to multiply.
function tensor_matmul_shared!(C, A, B; mxus = 1)
    # the MXU functions take any sizes: what is missing of a matrix counts as zeros
    @assert size(C) == (size(A, 1), size(B, 2)) && size(A, 2) == size(B, 1)
    backend = get_backend(C)
    cfg = mxu_config(backend, eltype(A), eltype(C))
    M, N, _ = mxu_shape(cfg)
    blocks = cld(size(C, 1), M) * cld(size(C, 2), N)
    kernel = tensor_matmul_shared_kernel!(backend, mxus * mxu_width(cfg))
    kernel(C, A, B, cfg; ndrange = blocks * mxu_width(cfg))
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

@test Array(tensor_matmul_shared!(fill!(C, 0), A, B)) ≈ product
@test Array(tensor_matmul_shared!(fill!(C, 0), A, B; mxus = 4)) ≈ product
