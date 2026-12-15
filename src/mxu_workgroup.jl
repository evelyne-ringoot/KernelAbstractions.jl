###
# Matrix multiply-accumulate for one workgroup
#
# The caller chooses the matrix regions and the outer loop over K tiles. At launch,
# KA uses the `@mxumem` tile shape, element types and workgroup size to select a
# workspace. The caller can keep C in that workspace across input tile pairs, or
# publish the result of a single pair immediately with `mxu_muladd!`.
###

"""
    work = @mxumem (TA, TC) (M, N, K) [factor=(p,q)]

Declare workspace for a whole workgroup to accumulate one `M×K` by `K×N` product.
The two inputs are read as `TA` and the accumulator as `TC`. Declare the workspace at
the top level of a [`@kernel`](@ref). Types and dimensions can be expressions of
kernel arguments, static parameters and constants available at launch.
Use [`mxu_load_c`](@ref) to seed the accumulator, [`mxu_muladd`](@ref) for each
pair of input regions, and [`mxu_store!`](@ref) to publish the result. For one
pair, [`mxu_muladd!`](@ref) combines all three steps. The workspace can be
reused after publication until the workgroup exits.
Supply the workgroup size with `kernel(backend, size)` or the launch keyword
`workgroupsize=size` so that the backend can plan its workspace before compilation.

The optional `factor` groups instruction tiles per cooperating unit on the lane-based
schedule. A whole-workgroup instruction uses its native grouping. The declared shape
stays `(M,N,K)` in both cases.
"""
macro mxumem(args...)
    error("assign `@mxumem (TA, TC) (M, N, K)` to a workspace at the top level of a kernel")
end

# The selected kernel method reports its workspace declarations and use of group
# reductions or scans. Padding is safe only if those collectives can index every lane.
struct MXUDeclarations end

# @mxumem calls this once per workgroup at entry with the physical size. Register fragments
# live in lane values. Backends that need storage return it here and release it at exit.
mxu_storage(::MXUConfig, workitems) = nothing

struct MXUWorkspace{Config, Storage, Items}
    cfg::Config
    storage::Storage
    workitems::Val{Items}
end
MXUWorkspace(cfg, storage) = MXUWorkspace(cfg, storage, Val(mxu_width(cfg)))
@inline mxu_workspace(cfg, workitems) = MXUWorkspace(cfg, mxu_storage(cfg, workitems), workitems)
@inline mxu_release(::MXUWorkspace) = nothing

function mxu_workgroup_config(backend, types, shape, factor, items, declarations = 1)
    types isa Tuple{Type, Type} || throw(ArgumentError("expected MXU input and accumulator types (TA,TC), got $types"))
    shape isa NTuple{3, Integer} && all(>(0), shape) ||
        throw(ArgumentError("MXU dimensions (M,N,K) must be positive integers, got $shape"))
    factor isa Tuple{Vararg{Integer}} && length(factor) <= 3 && all(>(0), factor) ||
        throw(ArgumentError("invalid MXU factor $factor"))
    TA, TC = types
    shape, factor = Int.(shape), Int.(factor)
    width = KI.supports_subgroups(backend) ? KI.sub_group_size(backend) : 32
    tile = MXUConfig{shape..., TA, TC, width}
    inst = mxu_instruction(backend, tile, Val(items), declarations)
    if inst === nothing
        mxu_supports_software(backend, TA, TC) ||
            throw(ArgumentError("unsupported MXU precision $TA → $TC on $backend"))
        @warn "Computing MXU tiles in software for $TA → $TC on $backend" maxlog = 1 _id = (:workgroup_mxu, typeof(backend), KI.device(backend), TA, TC) _group = :mxu_software
        inst = SoftMXU{width, TA, TC}
    end
    if !isempty(factor) && inst <: MXUConfig
        per_owner = mxu_piece_shape(shape, mxu_shape(inst()), factor)
        inst = MXUConfig{per_owner..., TA, TC, width, inst}
    end
    return tile{inst}()
end

@static if VERSION >= v"1.11"
    eval(Expr(:public, :mxu_shape, :mxu_width, :mxu_index, :mxu_count, :mxu_load_c, :mxu_muladd, :mxu_store!, :mxu_muladd!))
end

"""
    mxu_shape(work)

The whole workgroup's declared tile shape `(M,N,K)`.
"""
@inline mxu_shape(work::MXUWorkspace) = mxu_shape(work.cfg)

"""
    mxu_width(work)

The number of work-items that cooperate on one native or software operation.
"""
@inline mxu_width(work::MXUWorkspace) = mxu_width(work.cfg)

"""
    mxu_index(work)

The 1-based cooperating unit number of this work-item within its workgroup.
"""
@inline mxu_index(work::MXUWorkspace) = (KI.get_local_id().x - 1) ÷ mxu_width(work) + 1

"""
    mxu_count(work)

The number of cooperating units within this workgroup.
"""
@inline mxu_count(work::MXUWorkspace{C, S, Items}) where {C, S, Items} = Items ÷ mxu_width(work)

@inline function mxu_dimension_error(work)
    mxu_release(work)
    # The releasing warp must finish before any work-item reports the error.
    isnothing(work.storage) || KI.barrier()
    throw(DimensionMismatch("MXU tiles must have shapes (m,k), (k,n), (m,n) within the declared dimensions"))
end

@inline function mxu_check_tiles(work, dims, A, B)
    M, N, K = mxu_shape(work)
    m, k = size(A)
    n = size(B, 2)
    size(B, 1) == k && dims == (m, n) && m <= M && n <= N && k <= K || mxu_dimension_error(work)
    return nothing
end

"""
    mxu_muladd!(work, Ctile, Atile, Btile)

Collectively accumulate one tile product into the existing `Ctile`, using the workspace
declared by [`@mxumem`](@ref). All work-items call this operation in the same
[`@uniform`](@ref) statement with the same regions. Each region can independently be in
global or workgroup memory. `Ctile` must be disjoint from the input regions.

For a workspace of shape `(M,N,K)`, the input sizes `(m,k)`, `(k,n)` and output size
`(m,n)` must agree and fit the declaration. Short inputs are zero-padded and only the
valid output elements are written. Empty K leaves C untouched. On return the workgroup
can read the result and reuse the inputs.
"""
@inline function mxu_muladd!(work::MXUWorkspace, C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix)
    mxu_check_tiles(work, size(C), A, B)
    if !isempty(C) && size(A, 2) > 0
        mxu_update!(work, C, A, B)
    end
    KI.barrier()
    return nothing
end

# Each owner seeds one output rectangle, loads A and B for each K step and stores the result.
@inline function mxu_operation(work::MXUWorkspace{<:LaneMXU})
    op = mxu_instruction(work.cfg)()
    return op, mxu_shape(op)
end

@inline function mxu_accumulate(op, A, B, i, j, step, c)
    for p in 1:step:size(A, 2)
        a = mxu_load_a(op, A, i, p)
        b = mxu_load_b(op, B, p, j)
        c = mxu_muladd(op, a, b, c)
    end
    return c
end
@inline mxu_update_fragment(op, A, B, i, j, step, c) = mxu_accumulate(op, A, B, i, j, step, c)

# Lanes holding native fragments read whole blocks when every instruction tile of every K
# step lies inside A and B. Clipped tiles and partial steps keep the zero-filling reads.
# So does software: Intel's compiler fails to build its loop without the bounds checks.
@inline mxu_native(op::LaneMXU) = mxu_instruction(op)()
@inline mxu_native(op) = op
@inline mxu_update_fragment(op::MXUConfig, A, B, i, j, step, c) =
    mxu_update_fragment(op, mxu_native(op), A, B, i, j, step, c)
@inline mxu_update_fragment(op, ::SoftMXU, A, B, i, j, step, c) = mxu_accumulate(op, A, B, i, j, step, c)
@inline function mxu_update_fragment(op, native, A, B, i, j, step, c)
    m, n = mxu_shape(op)
    a = mxu_whole(mxu_operand(native, Val(:a)), A, i, 1, m, size(A, 2))
    b = mxu_whole(mxu_operand(native, Val(:b)), B, 1, j, size(B, 1), n)
    if a === nothing || b === nothing || !iszero(size(A, 2) % step) || !all(iszero, mxu_shape(op) .% mxu_shape(native))
        return mxu_accumulate(op, A, B, i, j, step, c)
    end
    return mxu_accumulate(op, a, b, i, j, step, c)
end

@inline function mxu_update!(work::MXUWorkspace, C, A, B)
    op, (m, n, k) = mxu_operation(work)
    M, N, _ = mxu_shape(work)
    # A piece spanning the declared height or width covers that axis even at an edge.
    tile_rows = m >= M ? 1 : cld(size(C, 1), m)
    tile_cols = n >= N ? 1 : cld(size(C, 2), n)
    for tile in (mxu_index(work) - 1):mxu_count(work):(tile_rows * tile_cols - 1)
        i, j = tile % tile_rows * m + 1, tile ÷ tile_rows * n + 1
        c = mxu_load_c(op, C, i, j)
        c = mxu_update_fragment(op, A, B, i, j, k, c)
        mxu_store!(op, C, i, j, c)
    end
    return nothing
end

# One workgroup owns the accumulator from seed to publication. Registers retain all
# rectangles assigned to a cooperating unit; a whole-workgroup instruction has one.
struct MXUAccumulator{Workspace, Values}
    dims::Dims{2}
    values::Values
end
@inline mxu_accumulator(::W, dims, values::V) where {W, V} = MXUAccumulator{W, V}(dims, values)

@inline function mxu_resident_fragments(f::F, work) where {F}
    op, (m, n, k) = mxu_operation(work)
    M, N, _ = mxu_shape(work)
    rows, owners = cld(M, m), mxu_count(work)
    return ntuple(Val(cld(rows * cld(N, n), owners))) do slot
        @inline
        tile = mxu_index(work) - 1 + (slot - 1) * owners
        return @inline f(op, slot, tile % rows * m + 1, tile ÷ rows * n + 1, k)
    end
end

"""
    acc = mxu_load_c(work, Ctile)

Collectively seed the workspace's accumulator from `Ctile`. Keep the returned
value across calls to [`mxu_muladd`](@ref) and publish it with [`mxu_store!`](@ref).
Use the same workspace for every call and its latest accumulator value. Each
workspace holds one live accumulator. All work-items must call these operations
in the same order with the same regions, inside [`@uniform`](@ref).
"""
@inline function mxu_load_c(work::MXUWorkspace, C::AbstractMatrix)
    M, N, _ = mxu_shape(work)
    m, n = size(C)
    m <= M && n <= N || mxu_dimension_error(work)
    values = mxu_resident_fragments(work) do op, _, i, j, _
        mxu_load_c(op, C, i, j)
    end
    KI.barrier()
    return mxu_accumulator(work, (m, n), values)
end

"""
    acc = mxu_muladd(work, Atile, Btile, acc)

Accumulate this pair of input regions into the resident value. Its output
dimensions must match the seeded tile, and its K must fit the workspace.
An empty K leaves the accumulator unchanged. Both inputs may be reused on return.
"""
@inline function mxu_muladd(work::W, A::AbstractMatrix, B::AbstractMatrix, acc::MXUAccumulator{W}) where {W <: MXUWorkspace}
    mxu_check_tiles(work, acc.dims, A, B)
    values = mxu_resident_fragments(work) do op, slot, i, j, k
        c = acc.values[slot]
        return i <= acc.dims[1] && j <= acc.dims[2] ? mxu_update_fragment(op, A, B, i, j, k, c) : c
    end
    KI.barrier()
    return mxu_accumulator(work, acc.dims, values)
end

"""
    mxu_store!(work, Ctile, acc)

Collectively publish the resident value into a region with the seeded dimensions.
All work-items can read the result and reuse the workspace on return.
"""
@inline function mxu_store!(work::W, C::AbstractMatrix, acc::MXUAccumulator{W}) where {W <: MXUWorkspace}
    size(C) == acc.dims || mxu_dimension_error(work)
    mxu_resident_fragments(work) do op, slot, i, j, _
        mxu_store!(op, C, i, j, acc.values[slot])
    end
    KI.barrier()
    return nothing
end
