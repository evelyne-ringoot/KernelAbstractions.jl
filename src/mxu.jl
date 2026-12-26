###
# Common MXU configuration and fragment operations
#
# `MXUConfig` describes a workgroup tile, one cooperating unit's tile or a native
# instruction. Register and software implementations share the bounded matrix reads,
# writes and fragment operations defined here.
###

# Instruction is another plan, a backend instruction marker, or Nothing for scalar arithmetic.
struct MXUConfig{M, N, K, TA, TC, Width, Instruction} end

mxu_shape(::MXUConfig{M, N, K}) where {M, N, K} = (M, N, K)
mxu_width(::MXUConfig{M, N, K, TA, TC, Width}) where {M, N, K, TA, TC, Width} = Width
mxu_instruction(::MXUConfig{M, N, K, TA, TC, Width, I}) where {M, N, K, TA, TC, Width, I} = I

# Register instruction shapes for this device and precision, preferred shape first.
mxu_shapes(::Backend, ::Type, ::Type) = ()

function mxu_register_instruction(backend, ::Type{<:MXUConfig{M, N, K, TA, TC, W}}) where {M, N, K, TA, TC, W}
    shapes = mxu_shapes(backend, TA, TC)
    isempty(shapes) && return nothing
    index = findfirst(native_shape -> all(iszero, (M, N, K) .% native_shape), shapes)
    return MXUConfig{shapes[something(index, 1)]..., TA, TC, W, typeof(backend)}
end

# A backend can specialize on the declared tile and workgroup size. The default
# selects a register instruction or returns nothing for software.
mxu_instruction(backend::Backend, tile, items, declarations) = mxu_register_instruction(backend, tile)

# The 32-bit registers each work-item can give its accumulators when `threads` work-items share
# the register file, without limit if the backend doesn't say. `mxu_registers(backend)` is all
# that one work-item can address.
mxu_accumulator_registers(::Backend, threads) = typemax(Int)

# For units that each keep one native piece of C: the shape of the first of `candidates`, in the
# backend's order of preference, that divides the tile into at most one piece per unit, in a
# workgroup of at least one unit padded to whole units, and whose C layout fits the registers.
# Recursion resolves each candidate's type when compiling; a loop dispatched at every launch.
mxu_unit_shape(backend, tile, items, ::Tuple{}) = nothing
function mxu_unit_shape(backend, (M, N, K), items, candidates::Tuple)
    op = first(candidates)
    (m, n, k), width = mxu_shape(op), mxu_width(op)
    units = cld(items, width)
    registers = mxu_accumulator_registers(backend, width * units)
    accumulators = cld(sizeof(mxu_operand(op, Val(:c), 0).registers), 4)
    fits = width <= items && all(iszero, (M, N, K) .% (m, n, k)) && M ÷ m * (N ÷ n) <= units && accumulators <= registers
    return fits ? (m, n, k) : mxu_unit_shape(backend, (M, N, K), items, Base.tail(candidates))
end

function mxu_piece_shape(shape, instruction, factor)
    return map(shape, instruction, ntuple(i -> Base.get(factor, i, 1), length(shape))) do limit, native, repeat
        repeat > limit ÷ native ? limit : repeat * native
    end
end

# Instruction coordinates count from the first element of the caller's tile.
@inline mxu_indices(X, i, j) = (firstindex(X, 1) - 1 + i, firstindex(X, 2) - 1 + j)

"""
    mxu_get(T, X::AbstractMatrix, i, j)

Read row `i` and column `j` of the tile as a `T`, or `zero(T)` outside the tile.
Positions start at one even when the axes of `X` have another origin.
"""
@inline function mxu_get(::Type{T}, X::AbstractMatrix, i, j) where {T}
    row, col = mxu_indices(X, i, j)
    return checkbounds(Bool, X, row, col) ? convert(T, @inbounds X[row, col]) : zero(T)
end

"""
    mxu_set!(X::AbstractMatrix, i, j, x)

Store `x` at tile position `(i,j)` when it lies inside the tile. Positions start
at one, as in [`mxu_get`](@ref).
"""
@inline function mxu_set!(X::AbstractMatrix, i, j, x)
    row, col = mxu_indices(X, i, j)
    if checkbounds(Bool, X, row, col)
        @inbounds X[row, col] = x
    end
    return
end

# Inline coordinate maps to avoid a device call per fragment element. A complete
# one-based tile of the requested type can use the bounds-free path.
@inline function mxu_load_values(position::F, ::Type{T}, X, count::Val, ::Val{Full} = Val(false)) where {F, T, Full}
    return ntuple(count) do i
        @inline
        r, c = @inline position(i - 1)
        Full ? (@inbounds X[r, c]) : mxu_get(T, X, r, c)
    end
end
@inline function mxu_store_c_values!(position::F, C, values::NTuple{N}, ::Val{Full} = Val(false)) where {F, N, Full}
    # Unrolling gives each tuple element a constant index so it can stay in a register.
    Extras.@unroll for i in 1:N
        r, c = @inline position(i - 1)
        if Full
            @inbounds C[r, c] = values[i]
        else
            mxu_set!(C, r, c, @inbounds(values[i]))
        end
    end
    return nothing
end

# A register layout maps each element to the caller's tile. A shared matrix describes
# its layout through indexing. Both take a one-based tile origin. The following
# mxu_muladd can wait for both operands when a backend uses asynchronous loads.
@inline mxu_load_a(op, A, i, k) = mxu_load_operand(mxu_operand(op, Val(:a)), A, i, k)
@inline mxu_load_b(op, B, k, j) = mxu_load_operand(mxu_operand(op, Val(:b)), B, k, j)
struct MXURegisterLayout{T, R, Position}
    type::Type{T}
    registers::Type{R}
    position::Position
end

# The native vector register of LLVM and of every backend's intrinsics.
const MXUVec{n, T} = NTuple{n, VecElement{T}}

# The calling work-item's zero-based lane in its unit. KA launches MXU workgroups linearly.
@inline mxu_lane(cfg::MXUConfig) = (KI.get_local_id(Int32).x - 1) % mxu_width(cfg)

# A lane's layout of A, B or C depends only on the lane, so the host can check it as well.
@inline mxu_operand(cfg::MXUConfig, side::Val) = mxu_operand(cfg, side, mxu_lane(cfg))
# Many instructions give a lane the same K slice of an A row and a B column, so A's layout
# describes both. A backend with asymmetric operands also defines B.
@inline function mxu_operand(cfg::MXUConfig, ::Val{:b}, lane)
    layout = mxu_operand(cfg, Val(:a), lane)
    return MXURegisterLayout(layout.type, layout.registers, e -> reverse(@inline layout.position(e)))
end

# Gather one native word at a time when it holds whole matrix scalars.
# A scalar that spans words uses the complete register representation.
mxu_words(::Type, R::Type) = (R, 1)
mxu_words(::Type{T}, R::Type{Tuple{W, Vararg{W, N}}}) where {T, W, N} =
    iszero(sizeof(W) % sizeof(T)) ? (W, N + 1) : (R, 1)

# Construct LLVM vector words directly so their elements stay in registers.
@inline mxu_word(::Type{R}, x) where {R} = reinterpret(R, x)
@inline mxu_word(::Type{R}, x::Tuple{R}) where {R} = only(x)
@inline mxu_word(::Type{R}, x::R) where {R} = x
@inline mxu_word(::Type{Tuple{VecElement{T}, Vararg{VecElement{T}, N}}}, x::Tuple{T, Vararg{T, N}}) where {T, N} =
    map(VecElement, x)

# Compiled once for all of a tile's registers, not once per register (see `@late_inline`).
@late_inline function mxu_load_operand(layout::MXURegisterLayout{T, R}, X, i, j) where {T, R}
    W, count = mxu_words(T, R)
    per = sizeof(W) ÷ sizeof(T)
    words = ntuple(Val(count)) do word
        @inline
        position(e) = (i, j) .+ (@inline layout.position((word - 1) * per + e))
        mxu_word(W, mxu_load_values(position, T, X, Val(per)))
    end
    return mxu_word(R, words)
end

# A load whose region of A or B fills the declared block reads it without a bounds check per
# element: with vector loads where the layout and dense memory allow, otherwise through MXUWhole.

# X, where the caller has checked a block of reads.
struct MXUWhole{T, X <: AbstractMatrix{T}} <: AbstractMatrix{T}
    parent::X
end
Base.size(X::MXUWhole) = size(X.parent)
@inline mxu_get(::Type{T}, X::MXUWhole, i, j) where {T} =
    convert(T, @inbounds X.parent[mxu_indices(X.parent, i, j)...])

# Dense device memory: the address of its first element and the bytes between its columns.
struct MXUDense{T, AS} <: AbstractMatrix{T}
    first::Core.LLVMPtr{T, AS}
    stride::Int
    size::Dims{2}
end
Base.size(X::MXUDense) = X.size
# A backend names its dense device matrix. Unit-range views reindex into it.
@inline mxu_dense(X) = nothing
@inline function mxu_dense(X::SubArray{T, 2, <:Any, <:Tuple{AbstractUnitRange, AbstractUnitRange}}) where {T}
    D = mxu_dense(parent(X))
    D === nothing && return nothing
    i, j = first.(parentindices(X)) .- first.(axes(parent(X)))
    return MXUDense(D.first + sizeof(T) * i + j * D.stride, D.stride, size(X))
end

# The position of a register that lies in its instruction tile as runs of consecutive rows of
# one column, each from a multiple of its length. `MXUColumn(col)` is one run in column `col`.
# `MXUColumn(position)` gives each element's position, and each word of `mxu_words` is a run.
# From aligned dense memory each run is one vector load.
struct MXUColumn{I}
    col::I
end
@inline (column::MXUColumn)(e) = (e, column.col)
@inline (column::MXUColumn{<:Function})(e) = @inline column.col(e)

# X as this lane reads it without bounds checks, or nothing. Its reads start at multiples of
# `rows` rows.
@inline mxu_whole(layout, X, rows, dense) = MXUWhole(X)
# A vector load is declared 4-byte aligned, which the address, the column stride, the register
# size and the rows between reads must keep. Its 32-bit column product is one multiply on every device.
@inline function mxu_whole(layout::MXURegisterLayout{T, R, <:MXUColumn}, X, rows, D::MXUDense{T}) where {T, R}
    aligned = iszero((UInt(D.first) | sizeof(T) * rows | D.stride | sizeof(R)) & 3)
    aligned & (max(D.stride, size(X, 2)) <= typemax(Int32)) || return nothing
    return MXUDense(D.first + layout.position.col * D.stride, D.stride, D.size)
end
# The vector R at p, declared 4-byte aligned. A backend can read it natively.
@inline mxu_load_vector(::Type{R}, p::Core.LLVMPtr{T, AS}) where {R, T, AS} =
    unsafe_load(reinterpret(Core.LLVMPtr{R, AS}, p), 1, Val(4))
@inline function mxu_load_operand(::MXURegisterLayout{T, R}, X::MXUDense{T}, i, j) where {T, R}
    address = X.first + sizeof(T) * (i - 1) + widemul((j - 1) % Int32, X.stride % Int32)
    return mxu_load_vector(R, address)
end
# An `MXUColumn(position)` register loads each word as a register of one run, at the word's
# first element. Where those cannot be vector loads, it reads its elements.
@inline mxu_run(::MXURegisterLayout{T, R}) where {T, R} = MXURegisterLayout(T, first(mxu_words(T, R)), MXUColumn(0))
@inline mxu_whole(layout::MXURegisterLayout{T, R, <:MXUColumn{<:Function}}, X, rows, D::MXUDense{T}) where {T, R} =
    something(mxu_whole(mxu_run(layout), X, rows, D), MXUWhole(X))
@inline function mxu_load_operand(layout::MXURegisterLayout{T, R, <:MXUColumn{<:Function}}, X::MXUDense{T}, i, j) where {T, R}
    W, count = mxu_words(T, R)
    words = ntuple(Val(count)) do word
        @inline
        r, c = (i, j) .+ (@inline layout.position((word - 1) * (sizeof(W) ÷ sizeof(T))))
        mxu_load_operand(mxu_run(layout), X, r, c)
    end
    return mxu_word(R, words)
end

# Work-items fill a shared destination in column-major logical order. A backend
# can specialize the transfer for sources that support a native block copy.
@inline mxu_load_operand(dest::AbstractMatrix, X, i, j) =
    mxu_copy_operand!(dest, X, i, j, KI.get_local_size(Int32).x)
@inline function mxu_copy_operand!(dest::AbstractMatrix{T}, X, i, j, threads) where {T}
    rows, cols = size(dest)
    for q in (KI.get_local_id(Int32).x - 1):threads:(rows * cols - 1)
        col, row = divrem(q, rows)
        @inbounds dest[row + 1, col + 1] = mxu_get(T, X, i + row, j + col)
    end
    return dest
end

# Accumulator transfers and arithmetic follow each instruction's representation.
function mxu_load_c end
function mxu_muladd end
function mxu_store! end
