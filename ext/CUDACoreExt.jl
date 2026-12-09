module CUDACoreExt

import KernelAbstractions: MXUConfig, mxu_shapes, mxu_load_a, mxu_load_b, mxu_fill, mxu_muladd,
    mxu_store!, mxu_get, mxu_set!
import CUDACore
using CUDACore: CUDABackend, BFloat16

# MXUs on NVIDIA's tensor cores, through the `mma` instructions of a warp. Unlike for `wmma`,
# it is specified which elements of a block the registers of a thread hold, so the threads
# load them themselves, and use zero for those that are beyond the size of the matrix.
const MXU{M, K, TA, TC} = MXUConfig{M, 8, K, TA, TC, 32, CUDABackend}

# The 0-based (row, column) of element `e` of the calling thread in a block of `A` with `M`
# rows; a thread holds `p` consecutive elements of a row. `B`: the same for 8 rows,
# transposed. `C`: the same with `p = 2`.
@inline function position(e, p, M)
    lane = (CUDACore.threadIdx().x - 1) % 32
    # m8n8k4 of `Float16`s, of which a warp computes four, each with 4 threads of either
    # half of the warp: a block has their 4 × 8 rows, and a thread holds a row of one
    M == 32 && return lane % 4 + lane ÷ 16 * 4 + lane ÷ 4 % 4 * 8, e
    return lane ÷ 4 + 8 * (e ÷ p % (M ÷ 8)), p * (lane % 4) + e % p + 4p * (e ÷ (p * M ÷ 8))
end

# a register of type `R` that holds the elements `x`, the first one in its lowest bits
const Vec2 = NTuple{2, VecElement{Float16}}
@inline pack(::Type{R}, x::Tuple{R}) where {R} = x[1]
@inline pack(::Type{Vec2}, x::NTuple{2, Float16}) = map(VecElement, x)
@inline pack(::Type{Int32}, x::NTuple{n, T}) where {n, T <: Union{Int8, UInt8, BFloat16}} = reduce(
    |, ntuple(d -> (@inline; Core.Intrinsics.zext_int(UInt32, x[d]) << (8 * sizeof(T) * (d - 1))), Val(n))
) % Int32
# the elements of the registers of an accumulator
@inline elements(c) = c
@inline elements(c::NTuple{n, Vec2}) where {n} = ntuple(e -> (@inline; c[(e + 1) ÷ 2][2 - e % 2].value), Val(2n))

# `n` registers of type `R` of the calling thread, which hold `get(position(e, p, M)...)`
# for `per` elements each: `e = per * (r - 1)` and the next ones
@inline registers(get::F, ::Type{R}, ::Val{n}, ::Val{per}, p, M) where {F, R, n, per} = ntuple(Val(n)) do r
    @inline
    pack(R, ntuple(d -> (@inline; get(position(per * (r - 1) + d - 1, p, M)...)), Val(per)))
end

@inline function mxu_store!(::MXU{M}, C, i, j, c) where {M}
    store!(C, i, j, elements(c), M)
    return
end
@inline store!(C, i, j, c::NTuple{n, T}, M) where {n, T} = ntuple(Val(n)) do e
    @inline
    row, col = position(e - 1, 2, M)
    # (m8n8k4 with `Float32` accumulators: bit 1 of the row and of the column are exchanged)
    swap = M == 32 && T === Float32 ? (row ⊻ col) & 2 : 0
    mxu_set!(C, i + (row ⊻ swap), j + (col ⊻ swap), @inbounds c[e])
end

# Whether a device has tensor cores. Those of compute capability 7.5 without them (GTX 16xx,
# T400 to T2000) can't be told from those with them (RTX 20xx, TITAN RTX, Quadro RTX, T4)
# by anything but their name.
tensor_cores(capability, name) = capability != v"7.5" || occursin(r"RTX|\bT4\b", name)

# The instructions: element types of `A`/`B` and of `C`, their name in the instruction,
# their register types, and the shapes with the compute capability they need. Integers wrap
# as in Julia (no `.satfinite`). The `Float32` (TF32) instructions use only 19 bits: not wired.
# `(32, 8, 4)` are the four products of an m8n8k4, the instruction of Volta, which share `B`.
const HALF = ((16, 8, 16) => v"8.0", (16, 8, 8) => v"7.5", (32, 8, 4) => v"7.0")
const BYTES = ((16, 8, 32) => v"8.0", (16, 8, 16) => v"8.0", (8, 8, 16) => v"7.5")
for (TA, TC, name, RA, RC, shapes) in (
        (Float16, Float32, "f32.f32", Vec2, Float32, HALF),
        (Float16, Float16, "f16.f16", Vec2, Vec2, HALF),
        (BFloat16, Float32, "bf16", Int32, Float32, ((16, 8, 16) => v"8.0", (16, 8, 8) => v"8.0")),
        (Float64, Float64, "f64", Float64, Float64, ((8, 8, 4) => v"8.0",)),
        (Int8, Int32, "s8", Int32, Int32, BYTES),
        (UInt8, Int32, "u8", Int32, Int32, BYTES),
    )
    @eval mxu_shapes(::CUDABackend, ::Type{$TA}, ::Type{$TC}) = let dev = CUDACore.device(), capability = CUDACore.capability(dev)
        tensor_cores(capability, capability == v"7.5" ? CUDACore.name(dev) : "") ?
            Tuple(shape for (shape, needed) in $shapes if capability >= needed) : ()
    end
    # the elements in a register, and the registers of a thread
    pa, pc = sizeof(RA) ÷ sizeof(TA), sizeof(RC) ÷ sizeof(TC)
    for ((M, N, K), _) in shapes
        m = M == 32 ? 8 : M   # the rows of the instruction, of which a warp computes `M ÷ m`
        na, nb, nc = M * K ÷ 32pa, K * (M ÷ m) ÷ 4pa, M ÷ 4pc
        cfg = MXU{M, K, TA, TC}
        # (the instruction returns a struct, which a homogeneous tuple isn't)
        D = NamedTuple{ntuple(r -> Symbol(:d, r), nc), NTuple{nc, RC}}
        args(x, n) = (:($x[$r]) for r in 1:n)
        @eval begin
            @inline mxu_load_a(::$cfg, A, i, j) =
                registers((r, c) -> mxu_get($TA, A, i + r, j + c), $RA, Val($na), Val($pa), $pa, $M)
            @inline mxu_load_b(::$cfg, B, i, j) =
                registers((c, r) -> mxu_get($TA, B, i + r, j + c % 8), $RA, Val($nb), Val($pa), $pa, $(8M ÷ m))
            @inline mxu_fill(::$cfg, value) =
                registers(Returns(convert($TC, value)), $RC, Val($nc), Val($pc), 2, $M)
            @inline mxu_muladd(::$cfg, a, b, c) = Tuple(
                ccall(
                    $"llvm.nvvm.mma.m$(m)n$(N)k$K.row.col.$name", llvmcall, $D,
                    ($(fill(RA, na + nb)...), $(fill(RC, nc)...)),
                    $(args(:a, na)...), $(args(:b, nb)...), $(args(:c, nc)...)
                )
            )
        end
    end
end

end
