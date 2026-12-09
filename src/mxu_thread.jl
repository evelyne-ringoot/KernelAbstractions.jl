###
# The matrix units in which every work-item holds its elements of a block in its own
# registers, as with NVIDIA's `mma.sync` and AMD's WMMA and MFMA: how their implementations
# access the matrices (`mxu_get`, `mxu_set!`), and the software implementation, which is
# one of them.
###

"""
    mxu_get(T, X::AbstractMatrix, i, j)

`X[i, j]` as a `T`, or `zero(T)` beyond the size of `X`. Implementations of the MXU
functions read block elements with it.
"""
@inline mxu_get(::Type{T}, X::AbstractMatrix, i, j) where {T} =
    checkbounds(Bool, X, i, j) ? convert(T, @inbounds X[i, j]) : zero(T)

"""
    mxu_set!(X::AbstractMatrix, i, j, x)

`X[i, j] = x`, unless that is beyond the size of `X`. Implementations of the MXU functions
write block elements with it.
"""
@inline function mxu_set!(X::AbstractMatrix, i, j, x)
    if checkbounds(Bool, X, i, j)
        @inbounds X[i, j] = x
    end
    return
end

## in software

# Plain Julia: no device instruction, shared memory or communication between work-items
# (see "In software" in docs/src/kernels.md). An `A` or `B` block is its matrix and
# position, tagged. The `C` block is a grid of equal `m×n` rectangles in registers, one per
# work-item: per term `k`, `mxu_muladd` loads `m` elements of `A` and `n` of `B` for `m * n`
# multiply-adds.
const SoftMXU{M, N, K, TA, TC, Width} = MXUConfig{M, N, K, TA, TC, Width, Nothing}

# `(m, n, P)`: the shape of the rectangles and how many are in a grid column. Of the grids
# of at most `Width` rectangles that cover `M×N`: smallest rectangles, then fewest loads
# `m + n`, then smallest `P`.
function mxu_rectangles(M, N, Width)
    shape(P) = (cld(M, P), cld(N, Width ÷ P))
    P = argmin(P -> (prod(shape(P)), sum(shape(P))), 1:Width)
    return shape(P)..., P
end
@generated mxu_rectangles(::SoftMXU{M, N, K, TA, TC, Width}) where {M, N, K, TA, TC, Width} =
    mxu_rectangles(M, N, Width)

# the shape of the rectangle of the calling work-item, and its first row and column from 0
@inline function mxu_rectangle(cfg::SoftMXU)
    m, n, P = mxu_rectangles(cfg)
    lane = (KI.get_local_id().x - 1) % mxu_width(cfg)
    return m, n, lane % P * m, lane ÷ P * n
end

# `x`, in a kernel only, like everything else that the MXU functions do: on the host the
# call has no method, and in a kernel it leaves no trace
@inline mxu_device(x) = (KI.get_local_id(); x)
@inline mxu_load_a(::SoftMXU, A, i, j) = mxu_device((Val(:a), A, Int(i), Int(j)))
@inline mxu_load_b(::SoftMXU, B, i, j) = mxu_device((Val(:b), B, Int(i), Int(j)))
@inline function mxu_fill(cfg::SoftMXU{M, N, K, TA, TC}, value) where {M, N, K, TA, TC}
    m, n = mxu_rectangle(cfg)
    return ntuple(_ -> convert(TC, value), Val(m * n))
end

@inline function mxu_muladd(
        cfg::SoftMXU{M, N, K, TA, TC}, (_, A, ai, aj)::Tuple{Val{:a}, Vararg},
        (_, B, bi, bj)::Tuple{Val{:b}, Vararg}, c::Tuple
    ) where {M, N, K, TA, TC}
    m, n, row, col = mxu_rectangle(cfg)
    # work-items whose rectangle is outside of the block compute nothing
    if row < M && col < N
        for k in 0:(K - 1)
            a = ntuple(r -> (@inline; mxu_inside(TC, TA, A, ai + row + r - 1, aj + k, row + r, M, m)), Val(m))
            b = ntuple(q -> (@inline; mxu_inside(TC, TA, B, bi + k, bj + col + q - 1, col + q, N, n)), Val(n))
            c = mxu_outer(c, a, b)
        end
    end
    return c
end

# `X[i, j]` as for `mxu_get`, for the row or column `r` (from 1) of a block that has `R`, in
# rectangles of `s`: zero beyond the block, which the last rectangles reach if they aren't whole
@inline mxu_inside(::Type{TC}, ::Type{TA}, X, i, j, r, R, s) where {TC, TA} =
    R % s == 0 || r <= R ? convert(TC, mxu_get(TA, X, i, j)) : zero(TC)

# `c + a * b'` for a column `a` and a row `b`: a rectangle, in column-major order
@inline mxu_outer(c::NTuple{S}, a::NTuple{m}, b) where {S, m} = ntuple(Val(S)) do s
    @inline
    @inbounds c[s] + a[(s - 1) % m + 1] * b[(s - 1) ÷ m + 1]
end

@inline function mxu_store!(cfg::SoftMXU{M, N}, C, i, j, c::NTuple{S}) where {M, N, S}
    m, _, row, col = mxu_rectangle(cfg)
    ntuple(Val(S)) do s
        @inline
        r, q = row + (s - 1) % m, col + (s - 1) ÷ m
        # the last rectangles can have rows and columns that the block doesn't
        if r < M && q < N
            mxu_set!(C, i + r, j + q, @inbounds c[s])
        end
    end
    return
end
