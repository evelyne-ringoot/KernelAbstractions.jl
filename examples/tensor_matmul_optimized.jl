# INCLUDE ROCM
# Select the backend before including this example, e.g. on a GPU allocation:
#     import CUDACore
#     const backend = CUDACore.CUDABackend()
#     include("examples/tensor_matmul_optimized.jl")
using KernelAbstractions, Test
using KernelAbstractions: mxu_load!, mxu_muladd!, mxu_store!
include(joinpath(dirname(pathof(KernelAbstractions)), "../examples/utils.jl"))

tile_shape(width::Integer) = (width, width)
tile_shape(shape::Tuple) = shape
@inline tile_axis(X, d, g, w) = (firstindex(X, d) + (g - 1) * w):min(firstindex(X, d) + g * w - 1, lastindex(X, d))
# A whole step has the constant length w, so the checks of its loads move out of the K loop.
@inline step_axis(X, d, g, w) = range(firstindex(X, d) + (g - 1) * w; length = w)

# The workgroup chooses one output rectangle and the matching rows of A and columns of B.
# It puts C in once, then Step columns of A and rows of B at a time, and stores C back.
@kernel function optimized_muladd!(C, @Const(A), @Const(B), ::Val{Step}, ::Val{Tile}, ::Val{Factor}) where {Step, Tile, Factor}
    a, b, c = @mxumem (eltype(A), eltype(C)) (tile_shape(Tile)..., Step) factor = Factor
    @uniform begin
        # Testing the step count shows the compiler that the loop runs, so it keeps one copy of C.
        steps = cld(size(A, 2), Step)
        steps < 1 && return
        m, n = tile_shape(Tile)
        gr, gc = @index(Group, NTuple)
        rows, cols = tile_axis(A, 1, gr, m), tile_axis(B, 2, gc, n)
        ct = view(C, tile_axis(C, 1, gr, m), tile_axis(C, 2, gc, n))
        mxu_load!(c, ct)
        # A tile inside C reads its whole steps of A and B under `@inbounds`, without checks.
        # Each step's loads follow the previous multiply, so the two overlap.
        whole = length(rows) == m && length(cols) == n ? size(A, 2) ÷ Step : 0
        if whole > 0
            @inbounds mxu_load!(a, view(A, rows, step_axis(A, 2, 1, Step)))
            @inbounds mxu_load!(b, view(B, step_axis(B, 1, 1, Step), cols))
            for k in 2:whole
                mxu_muladd!(c, a, b)
                @inbounds mxu_load!(a, view(A, rows, step_axis(A, 2, k, Step)))
                @inbounds mxu_load!(b, view(B, step_axis(B, 1, k, Step), cols))
            end
            mxu_muladd!(c, a, b)
        end
        for k in (whole + 1):steps
            mxu_load!(a, view(A, rows, tile_axis(A, 2, k, Step)))
            mxu_load!(b, view(B, tile_axis(B, 1, k, Step), cols))
            mxu_muladd!(c, a, b)
        end
        mxu_store!(ct, c)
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
    optimized_matmul!(backend, C, A, B; step, workgroupsize, tile, factor)

Accumulate A * B into C. Each workgroup of `workgroupsize` computes one `tile` of C, an
integer or `(m, n)`, and groups register instructions per cooperating unit by `factor`.
`step` sets how much of A and B one load holds: `step` columns of A and rows of B. All four
are required. The kernel takes each of them as a `Val` type parameter, so a tuner can search
over them.
"""
function optimized_matmul!(
        backend, C, A, B;
        step, workgroupsize, tile, factor
    )
    size(A, 2) == size(B, 1) && size(C) == (size(A, 1), size(B, 2)) ||
        throw(DimensionMismatch("expected C[M,N], A[M,K] and B[K,N]"))
    isempty(C) && return nothing
    shape = tile_shape(tile)
    ndrange = workgroupsize .* cld.(size(C), shape)
    return optimized_muladd!(backend, workgroupsize)(tile_parent(C), tile_parent(A), tile_parent(B), Val(step), Val(shape), Val(factor); ndrange)
end

# Four workgroups cover the output, and the last step of K adds the last terms to the seed.
A = KernelAbstractions.ones(backend, Float16, 67, 257)
B = KernelAbstractions.ones(backend, Float16, 257, 65)
seed = reshape(Float32.(1:(67 * 65)), 67, 65)
C = copyto!(KernelAbstractions.allocate(backend, Float32, size(seed)...), seed)
optimized_matmul!(backend, C, A, B; step = 8, workgroupsize = (16, 16), tile = (64, 64), factor = (2, 2))
synchronize(backend)
@test Array(C) == seed .+ 257.0f0
