# INCLUDE ROCM
# Select the backend before including this example, e.g. on a GPU allocation:
#     import CUDACore
#     const backend = CUDACore.CUDABackend()
#     include("examples/tensor_matmul_optimized.jl")
using KernelAbstractions, Test
using KernelAbstractions: mxu_load_c, mxu_muladd, mxu_store!
include(joinpath(dirname(pathof(KernelAbstractions)), "../examples/utils.jl"))

tile_shape(width::Integer) = (width, width)
tile_shape(shape::Tuple) = shape
matmul_tile(m, n, k) = min(m, n, k) >= 4096 ? (128, 256) : (64, 64)
tile_factor(tile) = tile_shape(tile) == (128, 256) ? (4, 8) : (2, 2)
@inline tile_axis(X, d, g, w) = (firstindex(X, d) + (g - 1) * w):min(firstindex(X, d) + g * w - 1, lastindex(X, d))

# The workgroup chooses one output rectangle and the matching rows of A and
# columns of B. Each caller-selected input panel contributes to the same accumulator.
@kernel function optimized_muladd!(C, @Const(A), @Const(B), ::Val{Tile} = Val(64), ::Val{Factor} = Val(tile_factor(Tile))) where {Tile, Factor}
    work = @mxumem (eltype(A), eltype(C)) (tile_shape(Tile)..., 256) factor = Factor
    @uniform begin
        iszero(size(A, 2)) && return
        m, n = tile_shape(Tile)
        r, c = @index(Group, NTuple)
        ct = view(C, tile_axis(C, 1, r, m), tile_axis(C, 2, c, n))
        acc = mxu_load_c(work, ct)
        for pair in 1:cld(size(A, 2), 256)
            at = view(A, tile_axis(A, 1, r, m), tile_axis(A, 2, pair, 256))
            bt = view(B, tile_axis(B, 1, pair, 256), tile_axis(B, 2, c, n))
            acc = mxu_muladd(work, at, bt, acc)
        end
        mxu_store!(work, ct, acc)
    end
end

# Keep a gathered view's index arrays on the parent. Otherwise a nested `view`
# slices those arrays inside the kernel. The identity permutation preserves both axes.
tile_parent(X) = X
function tile_parent(X::SubArray{T, 2}) where {T}
    gathered = any(i -> i isa AbstractArray && !(i isa AbstractRange), parentindices(X))
    return gathered ? PermutedDimsArray(X, (1, 2)) : X
end

"""
    optimized_matmul!(backend, C, A, B; workgroupsize, tile, factor)

Accumulate A * B into C with a 16×16 workgroup and input panels up to 256 K
elements deep. The 64×64 output tile groups register instructions with `factor=(2,2)`.
When M, N and K all reach 4096, the default is a 128×256 tile with `factor=(4,8)`.
The caller can set the workgroup size, tile and factor on any backend.
"""
function optimized_matmul!(
        backend, C, A, B;
        workgroupsize = (16, 16),
        tile = matmul_tile(size(C)..., size(A, 2)),
        factor = tile_factor(tile)
    )
    size(A, 2) == size(B, 1) && size(C) == (size(A, 1), size(B, 2)) ||
        throw(DimensionMismatch("expected C[M,N], A[M,K] and B[K,N]"))
    isempty(C) && return nothing
    shape = tile_shape(tile)
    ndrange = workgroupsize .* cld.(size(C), shape)
    return optimized_muladd!(backend, workgroupsize)(tile_parent(C), tile_parent(A), tile_parent(B), Val(shape), Val(factor); ndrange)
end

# Four workgroups cover the output and a second K panel adds the last term to the seed.
A = KernelAbstractions.ones(backend, Float16, 67, 257)
B = KernelAbstractions.ones(backend, Float16, 257, 65)
seed = reshape(Float32.(1:(67 * 65)), 67, 65)
C = copyto!(KernelAbstractions.allocate(backend, Float32, size(seed)...), seed)
optimized_matmul!(backend, C, A, B)
synchronize(backend)
@test Array(C) == seed .+ 257.0f0
