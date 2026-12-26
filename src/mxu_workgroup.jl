###
# Matrix multiply-accumulate for one workgroup
#
# The caller chooses the matrix regions and the outer loop over K tiles. At launch,
# KA uses the `@mxumem` tile shape, element types and workgroup size to select a
# workspace. The caller keeps C in that workspace across input tile pairs.
###

"""
    a, b, c = @mxumem (TA, TC) (M, N, K) [factor=(p,q)]

Declare three work areas for a whole workgroup: `a` for an `M×K` block of A, `b` for a
`K×N` block of B, both read as `TA`, and `c` for an `M×N` block of C in `TC`. `K` is the
depth of A and B that one load holds. Declare them at the top level of a [`@kernel`](@ref).
Types and dimensions can be expressions of kernel arguments, static parameters and
constants available at launch. Nothing else allocates or releases them.

Put regions in with [`mxu_load!`](@ref), compute with [`mxu_muladd!`](@ref) and write C
back with [`mxu_store!`](@ref). Supply the workgroup size with `kernel(backend, size)` or
the launch keyword `workgroupsize=size` so that the backend can plan the areas before
compilation.

The optional `factor` groups instruction tiles per cooperating unit on the lane-based
schedule. A whole-workgroup instruction uses its native grouping.

On a device without matrix units, each work-item holds its own A and B areas, so a large
`K` makes compilation slow. Declare a small `K` there.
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

"""
    MXUArea{Side}

A work area for A (`Side = :a`), B (`:b`) or C (`:c`), as returned by [`@mxumem`](@ref).
It holds the region last loaded into it. Operations change it in place.
"""
struct MXUArea{Side, Workspace, Values <: AbstractVector, Dims <: AbstractVector{Int}}
    work::Workspace
    values::Values  # the lane's fragments, see `mxu_resident_fragments`
    dims::Dims      # the size of the region last loaded
end
@inline MXUArea{Side}(work::W, values::V, dims::D) where {Side, W, V, D} = MXUArea{Side, W, V, D}(work, values, dims)

# The largest declared K that the software path compiles without a warning.
const MXU_SOFTWARE_MAX_K = 8

# A work-item's 32-bit registers, set in KA's extensions. Without a count, KA does not warn.
mxu_registers(backend) = nothing

function mxu_workgroup_config(backend, types, shape, factor, items, declarations = 1)
    types isa Tuple{Type, Type} || throw(ArgumentError("expected MXU input and accumulator types (TA,TC), got $types"))
    shape isa NTuple{3, Integer} && all(>(0), shape) ||
        throw(ArgumentError("MXU dimensions (M,N,K) must be positive integers, got $shape"))
    factor isa Tuple{Vararg{Integer}} && length(factor) <= 2 && all(>(0), factor) ||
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
        shape[3] > MXU_SOFTWARE_MAX_K &&
            @warn "Each work-item holds its own A and B areas in software, so compiling for K = $(shape[3]) is slow. Declare K ≤ $MXU_SOFTWARE_MAX_K." maxlog = 1 _id = (:workgroup_mxu_depth, typeof(backend), TA, TC) _group = :mxu_software
        inst = SoftMXU{width, TA, TC}
    end
    # A unit's piece holds the declared K, so one load fills every K step of an instruction.
    if inst <: MXUConfig
        per_owner = mxu_piece_shape(shape[1:2], mxu_shape(inst())[1:2], factor)
        inst = MXUConfig{per_owner..., shape[3], TA, TC, width, inst}
        # A unit holds A (m×k) for each of its block rows, B (k×n) for each block column and C (m×n)
        # for each block. The launch pads the workgroup to whole units. Beyond twice its registers,
        # the kernel spills and compiles slowly.
        (m, n), k = per_owner, shape[3]
        _, _, R, C = mxu_unit_grid(cld(shape[1], m), cld(shape[2], n), cld(items, width))
        words = ((R * m + C * n) * k * sizeof(TA) + R * C * m * n * sizeof(TC)) ÷ 4width
        registers = mxu_registers(backend)
        registers !== nothing && words > 2registers &&
            @warn "Each work-item holds $words registers of A, B and C, more than twice its $registers, so the kernel spills and compiles slowly. Use a larger factor or workgroup, or a smaller tile or K." maxlog = 1 _id = (:workgroup_mxu_registers, typeof(backend), shape, factor, items) _group = :mxu_registers
    end
    return tile{inst}()
end

@static if VERSION >= v"1.11"
    eval(Expr(:public, :MXUArea, :mxu_shape, :mxu_width, :mxu_index, :mxu_count, :mxu_load!, :mxu_muladd!, :mxu_store!, :mxu_synchronize))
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

# Each owner applies one instruction, or a piece of several, to its rectangles.
@inline function mxu_operation(work::MXUWorkspace{<:LaneMXU})
    op = mxu_instruction(work.cfg)()
    return op, mxu_shape(op)
end
# Lanes holding native fragments can read whole blocks, see `mxu_whole_input`.
@inline mxu_native(op::LaneMXU) = mxu_instruction(op)()
@inline mxu_native(op) = op

# One workgroup owns its three areas from `@mxumem` to exit. Each cooperating unit holds the
# values of the rectangles assigned to it; a whole-workgroup instruction has one.
@inline mxu_shape(area::MXUArea) = mxu_shape(area.work)
@inline mxu_width(area::MXUArea) = mxu_width(area.work)
@inline mxu_index(area::MXUArea) = mxu_index(area.work)
@inline mxu_count(area::MXUArea) = mxu_count(area.work)

# The block tile is a rows×cols grid of p×q blocks of instruction tiles. The units form a um×un
# grid, with um = gcd(rows, units). Unit u (from 0) takes block rows `u % um + r * um` and block
# columns `u ÷ um + c * un`, for r < R and c < C. A holds a value per block row, B per block
# column and C per block. Calls `f(op, index, i, j, (r + 1, c + 1))` for each value of `side`
# in column-major order, where (i, j) is the first element of its block.
@inline function mxu_resident_fragments(f::F, work, ::Val{S}) where {F, S}
    op, (m, n, _) = mxu_operation(work)
    M, N, _ = mxu_shape(work)
    um, un, unit_rows, unit_cols = mxu_unit_grid(cld(M, m), cld(N, n), mxu_count(work))
    R, C = S === :b ? 1 : unit_rows, S === :a ? 1 : unit_cols
    u = mxu_index(work) - 1
    return ntuple(Val(R * C)) do index
        Base.@constprop :none  # compile the body once, not once per index; the index folds after inlining
        @inline
        r, c = (index - 1) % R, (index - 1) ÷ R
        return @inline f(op, index, (u % um + r * um) * m + 1, (u ÷ um + c * un) * n + 1, (r + 1, c + 1))
    end
end
# The um×un grid of units over rows×cols blocks, and the number of block rows and columns of each unit.
@inline function mxu_unit_grid(rows, cols, units)
    um = mxu_gcd(rows, units)
    un = units ÷ um
    return um, un, rows ÷ um, cld(cols, un)
end
# Folds on every backend, unlike Base's `gcd`, which calls `abs` that SPIR-V backends override.
Base.@assume_effects :foldable mxu_gcd(a, b) = iszero(b) ? a : mxu_gcd(b, a % b)

# The rectangle of A, B or C that a unit's piece at (i, j) covers, and the declared size of each side.
@inline mxu_origin(::Val{:a}, i, j) = (i, 1)
@inline mxu_origin(::Val{:b}, i, j) = (1, j)
@inline mxu_origin(::Val{:c}, i, j) = (i, j)
@inline mxu_limits(work, ::Val{:a}) = mxu_shape(work)[1], mxu_shape(work)[3]
@inline mxu_limits(work, ::Val{:b}) = mxu_shape(work)[3], mxu_shape(work)[2]
@inline mxu_limits(work, ::Val{:c}) = mxu_shape(work)[1], mxu_shape(work)[2]

# A region of A or B that fills the declared block is read without a bounds check per element,
# decided once per load: with vector loads where the layout and dense memory allow, otherwise
# through MXUWhole. Inside `@inbounds` the caller vouches for its size. Clipped tiles, short
# steps and software keep zero-filling reads.
@inline mxu_whole_input(work, ::Val{:c}, X) = nothing
@inline mxu_whole_input(work, side, X) = mxu_whole_input(work, first(mxu_operation(work)), side, X)
@inline mxu_whole_input(work, op, side, X) = nothing
@inline mxu_whole_input(work, op::MXUConfig, side, X) = mxu_whole_input(work, op, mxu_native(op), side, X)
@inline mxu_whole_input(work, op, ::SoftMXU, ::Val, X) = nothing
@inline function mxu_whole_input(work, op, native, side::Val{S}, X) where {S}
    # Every piece lies inside the block and every instruction inside its piece.
    all(iszero, mxu_shape(work) .% mxu_shape(op)) && all(iszero, mxu_shape(op) .% mxu_shape(native)) || return nothing
    return mxu_whole(mxu_operand(native, side), X, mxu_shape(native)[S === :a ? 1 : 3], mxu_dense(X))
end
# A unit without a piece reads the last one, so that its reads stay inside the region. Neither
# `mxu_muladd!` nor `mxu_store!` uses it.
@inline mxu_inside(work, op, i, j) = min(i, mxu_shape(work)[1] - mxu_shape(op)[1] + 1), min(j, mxu_shape(work)[2] - mxu_shape(op)[2] + 1)

@inline mxu_load_input(op, ::Val{:c}, C, i, j) = mxu_load_c(op, C, i, j)
@inline mxu_load_input(op, ::Val{:a}, A, i, j) = mxu_load_a(op, A, i, j)
@inline mxu_load_input(op, ::Val{:b}, B, i, j) = mxu_load_b(op, B, i, j)
# A reload sees the area's current value. A backend whose value carries state, such as B200's
# barrier phase, keeps it from there.
@inline mxu_reload(op, side, X, i, j, old) = mxu_load_input(op, side, X, i, j)
@inline mxu_reload(op, ::Val{:c}, C, i, j, old) = mxu_load_c(op, C, i, j, old)
@inline mxu_load_c(op, C, i, j, old) = mxu_load_c(op, C, i, j)

# An area starts empty: zeros in registers. A backend whose areas are memory names them here.
struct MXUEmpty{T} <: AbstractMatrix{T} end
Base.size(::MXUEmpty) = (0, 0)
@inline mxu_initial(op, side::Val{:c}) = mxu_load_input(op, side, MXUEmpty{mxu_types(op)[2]}(), 1, 1)
@inline mxu_initial(op, side) = mxu_load_input(op, side, MXUEmpty{mxu_types(op)[1]}(), 1, 1)
@inline mxu_types(::MXUConfig{M, N, K, TA, TC}) where {M, N, K, TA, TC} = (TA, TC)
@inline mxu_types(work::MXUWorkspace) = mxu_types(work.cfg)

@inline mxu_initial_values(work, side) = mxu_resident_fragments((op, _, _, _, _) -> mxu_initial(op, side), work, side)

# `@kernel` allocates each area's storage and fills it here. `ntuple` in
# `mxu_resident_fragments` gives each value a constant index, so the storage stays in registers.
@inline function mxu_area(work, side::Val{S}, initial, values, dims) where {S}
    area = MXUArea{S}(work, values, dims)
    mxu_resident_fragments(work, side) do _, index, _, _, _
        @inbounds values[index] = initial[index]
        return nothing
    end
    mxu_dims!(area, (0, 0))
    return area
end
@inline mxu_dims(area::MXUArea) = @inbounds (area.dims[1], area.dims[2])
@inline function mxu_dims!(area::MXUArea, (m, n))
    @inbounds area.dims[1], area.dims[2] = m, n
    return nothing
end

"""
    mxu_load!(area, X)

Put the region `X` into a work area from [`@mxumem`](@ref). `X` can be global or shared,
of size up to `(M,K)` for A, `(K,N)` for B and `(M,N)` for C. A shorter region is
zero-padded. Inside `@inbounds`, a region of A or B must have the declared size and is read
without bounds checks. Before overwriting `X`, call [`mxu_synchronize`](@ref).
"""
Base.@propagate_inbounds function mxu_load!(area::MXUArea{S}, X::AbstractMatrix) where {S}
    work, side = area.work, Val(S)
    all(size(X) .<= mxu_limits(work, side)) || mxu_dimension_error(work)
    # The caller's `@inbounds` vouches for the size; otherwise it is checked here.
    checked = @boundscheck(true) === true
    whole = checked && size(X) != mxu_limits(work, side) ? nothing : mxu_whole_input(work, side, X)
    whole === nothing ? mxu_load_pieces!(area, side, X, false) : mxu_load_pieces!(area, side, whole, true)
    mxu_dims!(area, size(X))
    return nothing
end
@inline function mxu_load_pieces!(area, side, X, whole)
    mxu_resident_fragments(area.work, side) do op, index, i, j, _
        origin = whole ? mxu_inside(area.work, op, i, j) : (i, j)
        @inbounds area.values[index] = mxu_reload(op, side, X, mxu_origin(side, origin...)..., area.values[index])
        return nothing
    end
    return nothing
end

"""
    mxu_muladd!(c, a, b)

Add `a * b` to `c` for the regions last loaded into the three areas. Their sizes must
agree: `(m,k)` for A, `(k,n)` for B and `(m,n)` for C. An empty K leaves `c` unchanged.
"""
@inline function mxu_muladd!(c::MXUArea{:c, W}, a::MXUArea{:a, W}, b::MXUArea{:b, W}) where {W}
    (m, k), (k2, n) = mxu_dims(a), mxu_dims(b)
    k == k2 && mxu_dims(c) == (m, n) || mxu_dimension_error(c.work)
    iszero(k) && return nothing
    mxu_resident_fragments(c.work, Val(:c)) do op, index, i, j, (row, col)
        if i <= m && j <= n
            @inbounds c.values[index] = mxu_muladd(op, a.values[row], b.values[col], c.values[index])
        end
        return nothing
    end
    return nothing
end

"""
    mxu_store!(C, c)

Collectively write the area `c` into `C`, which has the size last loaded into `c`. Every
work-item can read `C` on return.
"""
@inline function mxu_store!(C::AbstractMatrix, c::MXUArea{:c})
    size(C) == mxu_dims(c) || mxu_dimension_error(c.work)
    mxu_resident_fragments(c.work, Val(:c)) do op, index, i, j, _
        mxu_store!(op, C, i, j, @inbounds c.values[index])
    end
    KI.barrier()
    return nothing
end

"""
    mxu_synchronize(areas...)

Wait until the whole workgroup has finished loading these areas. Afterwards, the regions
they were loaded from can be overwritten. On most devices this is a workgroup barrier.
"""
@inline function mxu_synchronize(areas::MXUArea...)
    foreach(area -> mxu_wait(area.work), areas)
    KI.barrier()
    return nothing
end
# A backend with asynchronous loads waits here for the calling work-item's copies.
@inline mxu_wait(work) = nothing
