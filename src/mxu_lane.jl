###
# Register fragments held by the lanes of one cooperating unit
#
# A unit can cover its output tile with several matrix instructions. Each lane loads
# its fragments of A, B and C, accumulates across the K instruction tiles, and stores
# its elements of C within the bounds of the caller's view.
###

# Each lane holds a fragment for each instruction tile. With P, Q, R instruction tiles
# along M, N, K, its operands and accumulator are indexed as a[p][r], b[r][q], c[p][q].
const LaneMXU{M, N, K, TA, TC, Width, Instruction <: MXUConfig} =
    MXUConfig{M, N, K, TA, TC, Width, Instruction}

# The instruction, its matrix shape, and the number of its tiles along M, N and K.
@inline function mxu_instruction_grid(cfg::LaneMXU)
    instruction = mxu_instruction(cfg)()
    (M, N, K), (m, n, k) = mxu_shape(cfg), mxu_shape(instruction)
    return instruction, (m, n, k), (Val(cld(M, m)), Val(cld(N, n)), Val(cld(K, k)))
end

# A tuple of rows, each containing the values of f(x, y) for its columns.
@inline mxu_grid(f::F, X::Val, Y::Val) where {F} = ntuple(X) do x
    @inline
    ntuple(Y) do y
        @inline
        @inline f(x, y)
    end
end

# Restrict fragment reads and writes to this tile, including when the parent is an edge view.
struct MXUTileView{T, X <: AbstractMatrix{T}} <: AbstractMatrix{T}
    parent::X
    i::Int
    j::Int
    size::NTuple{2, Int}
end
Base.size(tile::MXUTileView) = tile.size
@inline Base.getindex(tile::MXUTileView{T}, i::Int, j::Int) where {T} =
    mxu_get(T, tile.parent, tile.i + i, tile.j + j)
@inline Base.setindex!(tile::MXUTileView, x, i::Int, j::Int) =
    mxu_set!(tile.parent, tile.i + i, tile.j + j, x)
# A whole block covers its tiles, so their reads skip the tile's bounds as well.
@inline mxu_get(::Type{T}, tile::MXUTileView{<:Any, <:MXUWhole}, i, j) where {T} =
    mxu_get(T, tile.parent, tile.i + i, tile.j + j)
@inline mxu_load_operand(layout::MXURegisterLayout, tile::MXUTileView{<:Any, <:MXUDense}, i, j) =
    mxu_load_operand(layout, tile.parent, tile.i + i, tile.j + j)

# Load or store the lane's fragment for each instruction tile. D selects the pair of
# dimensions from (M, N, K) used by the operand or accumulator.
@inline function mxu_map_fragments(f::F, cfg::LaneMXU, X, i, j, ::Val{D}, c...) where {F, D}
    instruction, shape, counts = mxu_instruction_grid(cfg)
    r, s = D
    tile = MXUTileView(X, i - 1, j - 1, (mxu_shape(cfg)[r], mxu_shape(cfg)[s]))
    return mxu_grid(counts[r], counts[s]) do x, y
        f(instruction, tile, (x - 1) * shape[r] + 1, (y - 1) * shape[s] + 1, map(c -> c[x][y], c)...)
    end
end
@inline mxu_load_a(cfg::LaneMXU, A, i, j) = mxu_map_fragments(mxu_load_a, cfg, A, i, j, Val((1, 3)))
@inline mxu_load_b(cfg::LaneMXU, B, i, j) = mxu_map_fragments(mxu_load_b, cfg, B, i, j, Val((3, 2)))
@inline mxu_load_c(cfg::LaneMXU, C, i, j) = mxu_map_fragments(mxu_load_c, cfg, C, i, j, Val((1, 2)))
@inline mxu_store!(cfg::LaneMXU, C, i, j, c) =
    (mxu_map_fragments(mxu_store!, cfg, C, i, j, Val((1, 2)), c); nothing)
@inline function mxu_muladd(cfg::LaneMXU, a, b, c)
    instruction, _, (P, Q, _) = mxu_instruction_grid(cfg)
    return mxu_grid((p, q) -> mxu_dot(instruction, a[p], b, q, c[p][q]), P, Q)
end

# Accumulate the row of A fragments against column q of B over the K instruction tiles.
@inline mxu_dot(instruction, ::Tuple{}, ::Tuple{}, q, c) = c
@inline mxu_dot(instruction, a::Tuple, b::Tuple, q, c) =
    mxu_dot(instruction, Base.tail(a), Base.tail(b), q, mxu_muladd(instruction, first(a), first(b)[q], c))

# A register adapter maps each element of the calling lane's accumulator to its
# zero-based (row, column) within the instruction tile. Loading and storing share this map.
function mxu_accumulator_position end
function mxu_accumulator_type end

# Register instructions consume these same scalar C values in their native register
# type. The coordinate map is shared between the load and the final store.
@inline function mxu_load_c(cfg::MXUConfig{M, N, K, TA, TC, W, I}, C, i, j) where {M, N, K, TA, TC, W, I <: Backend}
    layout = MXURegisterLayout(TC, mxu_accumulator_type(cfg), e -> mxu_accumulator_position(cfg, e))
    return mxu_load_operand(layout, C, i, j)
end
@inline function mxu_store!(cfg::MXUConfig{M, N, K, TA, TC, W, I}, C, i, j, c) where {M, N, K, TA, TC, W, I <: Backend}
    position(e) = (i, j) .+ mxu_accumulator_position(cfg, e)
    values = reinterpret(NTuple{M * N ÷ W, TC}, c)
    return mxu_store_c_values!(position, C, values)
end
