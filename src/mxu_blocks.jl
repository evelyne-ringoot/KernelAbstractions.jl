###
# On top of mxu.jl and mxu_thread.jl, what a kernel otherwise handles itself because a
# workgroup isn't an MXU: the blocks that each MXU computes (`mxu_blocks`), the product for
# one (`mxu_muladd!`), and its place in the shared memory of the workgroup (`mxu_localmem`,
# `mxu_copyto!`). And blocks that aren't one device instruction (`factor`, `shape`): they
# are multiplied in parts.
###

# the shape of the blocks of `mxu_config`: `shape`, or `factor` blocks of `instruction`
function mxu_block_shape(instruction, factor, shape)
    isempty(factor) || shape === nothing ||
        throw(ArgumentError("the blocks have a `factor` or a `shape`, not both: got $factor and $shape"))
    shape = something(shape, instruction .* (factor..., 1, 1, 1)[1:3])
    length(factor) <= 3 && all(>(0), shape) || throw(
        ArgumentError("`shape` and the up to 3 entries of `factor` have to be positive, got $shape and $factor")
    )
    return shape
end

"""
    mxu_blocks(cfg::MXUConfig, C::AbstractMatrix)

The first indices `(i, j)` of the `M×N` blocks of `C` that the MXU of the calling work-item
computes: every `mxu_count(cfg)`-th block, from block `mxu_index(cfg)` on. Together, the
MXUs of any launch compute all blocks. The MXUs of a workgroup get equally many, so that
they reach the same [`@synchronize`](@ref)s: for that, the last one of some can be a block
beyond the columns of `C`, of which nothing is stored. Loads for it are performed where the
matrix has the elements, as `A` has for the rows of such a block in a product.
"""
@inline function mxu_blocks(cfg::MXUConfig, C::AbstractMatrix)
    M, N, _ = mxu_shape(cfg)
    rows = cld(size(C, 1), M)
    # as many as the first MXU of the workgroup, this many MXUs before
    mxu = (KI.get_local_id().x - 1) ÷ mxu_width(cfg)
    blocks = (mxu_index(cfg) - 1 - mxu):mxu_count(cfg):(rows * cld(size(C, 2), N) - 1)
    return (((block + mxu) % rows * M + 1, (block + mxu) ÷ rows * N + 1) for block in blocks)
end

"""
    mxu_muladd!(cfg::MXUConfig, C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, i, j)

Add to the `M×N` block of `C` that starts at `C[i, j]` the product of its rows of `A` and
its columns of `B`: `C[i:i+M-1, j:j+N-1] += A[i:i+M-1, :] * B[:, j:j+N-1]`, with zeros for
what is beyond the size of a matrix. It is the loop over the `M×K` blocks of
`A` and `K×N` blocks of `B` with the functions below it, for a kernel that has nothing else
to do with the blocks: [`mxu_fill`](@ref), [`mxu_load_a`](@ref), [`mxu_load_b`](@ref),
[`mxu_muladd`](@ref), and a store that adds.
"""
@inline function mxu_muladd!(cfg::MXUConfig, C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, i, j)
    c = mxu_fill(cfg, 0)
    for k in 1:mxu_shape(cfg)[3]:size(A, 2)
        c = mxu_muladd(cfg, mxu_load_a(cfg, A, i, k), mxu_load_b(cfg, B, k, j), c)
    end
    return mxu_store!(cfg, MXUAdd(C), i, j, c)
end

# `C`, for a store that adds to its elements
struct MXUAdd{T, X <: AbstractMatrix{T}} <: AbstractMatrix{T}
    parent::X
end
Base.size(C::MXUAdd) = size(C.parent)
@inline function mxu_set!(C::MXUAdd, i, j, x)
    if checkbounds(Bool, C.parent, i, j)
        @inbounds C.parent[i, j] += x
    end
    return
end

## in shared memory

"""
    mxu_copyto!(cfg::MXUConfig, shared::AbstractMatrix, X::AbstractMatrix, i, j)
    mxu_copyto!(cfg::MXUConfig, X::AbstractMatrix, i, j, shared::AbstractMatrix)

Copy the block of `X` that starts at `X[i, j]` to the matrix `shared` in shared memory, whose
size it has, or `shared` back to `X`. Every work-item of the MXU copies a share. Elements
beyond the size of `X` are read as zeros and not stored. [`@synchronize`](@ref) before the
copy is used. `shared` is a [`@localmem`](@ref) array if the workgroups have one MXU, or
all their MXUs copy the same block; else the [`mxu_localmem`](@ref) of the MXU.
"""
@inline mxu_copyto!(cfg::MXUConfig, shared::AbstractMatrix, X::AbstractMatrix, i::Integer, j::Integer) =
    mxu_share((e, row, col) -> @inbounds(shared[e] = mxu_get(eltype(shared), X, i + row, j + col)), cfg, shared)
@inline mxu_copyto!(cfg::MXUConfig, X::AbstractMatrix, i::Integer, j::Integer, shared::AbstractMatrix) =
    mxu_share((e, row, col) -> mxu_set!(X, i + row, j + col, @inbounds shared[e]), cfg, shared)

# `f(e, row, col)` for the elements `e` of `shared` that the calling work-item copies (`row`,
# `col` from 0): every `Width`-th one, from its number in the MXU on
@inline function mxu_share(f::F, cfg, shared) where {F}
    e = (KI.get_local_id().x - 1) % mxu_width(cfg) + 1
    while e <= length(shared)
        col, row = divrem(e - 1, size(shared, 1))
        @inline f(e, row, col)
        e += mxu_width(cfg)
    end
    return
end

"""
    mxu_localmem(cfg::MXUConfig, localmem::AbstractArray{<:Any, 3})

The matrix `localmem[:, :, n]` of the MXU of the calling work-item, the `n`-th of its
workgroup. It is its own place in a [`@localmem`](@ref) array that has a matrix for each of
the `cld(prod(@groupsize()), mxu_width(cfg))` MXUs of a workgroup. `@localmem` takes that number
only from a kernel with a static workgroup size, `kernel(backend, workgroupsize)`: without,
the kernel doesn't compile. An MXU without a matrix in `localmem` is a `BoundsError`, unless
the kernel has `inbounds = true`.
"""
@inline mxu_localmem(cfg::MXUConfig, localmem::AbstractArray{<:Any, 3}) =
    view(localmem, :, :, (KI.get_local_id().x - 1) ÷ mxu_width(cfg) + 1)

## in parts

# Blocks of any shape, multiplied in parts of the shape of `Instruction`, the configuration
# of a device instruction. With `p`, `q`, `r` the parts along `M`, `N`, `K`, the work-items
# hold `a[p][r]`, `b[r][q]` and `c[p][q]`.
const PartMXU{M, N, K, TA, TC, Width, Instruction <: MXUConfig} =
    MXUConfig{M, N, K, TA, TC, Width, Instruction}

# the configuration and the shape of the parts, and their number in each dimension
@inline function mxu_parts(cfg::PartMXU)
    part = mxu_instruction(cfg)()
    (M, N, K), (m, n, k) = mxu_shape(cfg), mxu_shape(part)
    return part, (m, n, k), (Val(cld(M, m)), Val(cld(N, n)), Val(cld(K, k)))
end

# `f(x, y)` for the parts `x` and `y` of two dimensions
@inline mxu_grid(f::F, X::Val, Y::Val) where {F} = ntuple(X) do x
    @inline
    ntuple(Y) do y
        @inline
        @inline f(x, y)
    end
end

# The block of `X` of this size at the offset `(i, j)`: zeros beyond `X`, and nothing beyond
# its own size. Parts access it through `mxu_get` and `mxu_set!`.
struct MXUBlock{T, X <: AbstractMatrix{T}} <: AbstractMatrix{T}
    parent::X
    i::Int
    j::Int
    size::NTuple{2, Int}
end
Base.size(block::MXUBlock) = block.size
@inline Base.getindex(block::MXUBlock{T}, i::Int, j::Int) where {T} =
    mxu_get(T, block.parent, block.i + i, block.j + j)
@inline Base.setindex!(block::MXUBlock, x, i::Int, j::Int) =
    mxu_set!(block.parent, block.i + i, block.j + j, x)

# `f(part, block, i, j, c[x][y]...)` for every part `(x, y)` of the block of `X` at
# `X[i, j]`; the `i, j` given to `f` are where the part starts in `block`. `D` says which
# two of `(M, N, K)` are its rows and columns.
@inline function mxu_each(f::F, cfg::PartMXU, X, i, j, ::Val{D}, c...) where {F, D}
    part, shape, parts = mxu_parts(cfg)
    r, s = D
    block = MXUBlock(X, i - 1, j - 1, (mxu_shape(cfg)[r], mxu_shape(cfg)[s]))
    return mxu_grid(parts[r], parts[s]) do x, y
        f(part, block, (x - 1) * shape[r] + 1, (y - 1) * shape[s] + 1, map(c -> c[x][y], c)...)
    end
end
@inline mxu_load_a(cfg::PartMXU, A, i, j) = mxu_each(mxu_load_a, cfg, A, i, j, Val((1, 3)))
@inline mxu_load_b(cfg::PartMXU, B, i, j) = mxu_each(mxu_load_b, cfg, B, i, j, Val((3, 2)))
@inline mxu_store!(cfg::PartMXU, C, i, j, c) =
    (mxu_each(mxu_store!, cfg, C, i, j, Val((1, 2)), c); nothing)
@inline function mxu_fill(cfg::PartMXU, value)
    part, _, (P, Q, _) = mxu_parts(cfg)
    return mxu_grid((p, q) -> mxu_fill(part, value), P, Q)
end
@inline function mxu_muladd(cfg::PartMXU, a, b, c)
    part, _, (P, Q, _) = mxu_parts(cfg)
    return mxu_grid((p, q) -> mxu_dot(part, a[p], b, q, c[p][q]), P, Q)
end

# `c + a[1] * b[1][q] + a[2] * b[2][q] + ...`, for a row of parts of `a` and the column `q`
# of those of `b`
@inline mxu_dot(part, ::Tuple{}, ::Tuple{}, q, c) = c
@inline mxu_dot(part, a::Tuple, b::Tuple, q, c) =
    mxu_dot(part, Base.tail(a), Base.tail(b), q, mxu_muladd(part, first(a), first(b)[q], c))
