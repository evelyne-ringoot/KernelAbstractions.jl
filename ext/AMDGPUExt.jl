module AMDGPUExt

import KernelAbstractions
import KernelAbstractions: MXUConfig, mxu_shapes, mxu_load_a, mxu_load_b, mxu_fill,
    mxu_muladd, mxu_store!, mxu_get, mxu_set!
import AMDGPU
import AMDGPU.Device.WMMA_RDNA3 as WMMA

KernelAbstractions.fold_threshold(::AMDGPU.ROCBackend) = 16

# MXUs on the WMMA instructions of RDNA 3, which work on wavefronts of 32 work-items. Lane
# `l` holds row `l % 16` of a block of `A`, column `l % 16` of a block of `B`, and every
# other element of that column of a block of `C`, from row `l ÷ 16` on (as in AMDGPU.jl's
# `load_a`, `load_b` and `store_d`). The lanes load them themselves, to use zero for the
# elements that are beyond the size of the matrix.
const MXU{TA} = MXUConfig{16, 16, 16, TA, Float32, 32, AMDGPU.ROCBackend}

@inline lane() = unsafe_trunc(Int32, AMDGPU.Device.activelane())

# The matrix instructions of the active device, by its architecture and the size of the
# wavefronts that its kernels are compiled for: WMMA (RDNA 3), MFMA (the Instinct MI200 and
# MI300 series), or none.
function instructions()
    dev = AMDGPU.device()
    arch, width = AMDGPU.HIP.gcn_arch(dev), AMDGPU.HIP.wavefrontsize(dev)
    startswith(arch, "gfx11") && width == 32 && return :wmma
    return any(startswith(arch), ("gfx90a", "gfx94")) && width == 64 ? :mfma : :none
end
mxu_shapes(::AMDGPU.ROCBackend, ::Type{<:Union{Float16, AMDGPU.BFloat16}}, ::Type{Float32}) =
    instructions() === :none ? () : ((16, 16, 16),)

# The fragment of the calling lane: `get(l, k)` for the 16 elements `k`, from 0, of its row
# or column `l` of a block. The instructions take elements of type `TA` as an `R`.
for (TA, R) in ((Float16, Float16), (AMDGPU.BFloat16, Int16))
    @eval @inline function fragment(get::F, ::Type{$TA}) where {F}
        l = lane() % 16
        return WMMA.FragmentA{$R}(
            ntuple(k -> (@inline; VecElement(reinterpret($R, @inline get(l, k - 1)))), Val(16))
        )
    end
end
@inline mxu_load_a(::MXU{TA}, A, i, j) where {TA} = fragment((l, k) -> mxu_get(TA, A, i + l, j + k), TA)
@inline mxu_load_b(::MXU{TA}, B, i, j) where {TA} = fragment((l, k) -> mxu_get(TA, B, i + k, j + l), TA)
@inline mxu_fill(::MXU, value) = WMMA.fill_c(Float32, convert(Float32, value))
@inline mxu_muladd(::MXU, a, b, c) = WMMA.mma(a, b, c)
@inline function mxu_store!(::MXU, C, i, j, c)
    l = lane()
    for k in 0:7
        mxu_set!(C, i + 2k + l ÷ 16, j + l % 16, c.data[k + 1].value)
    end
    return
end

# MXUs on the MFMA instructions of the "matrix cores" of the Instinct MI200 and MI300 series,
# which work on wavefronts of 64 work-items. Lane `l` holds `K ÷ 4` consecutive elements of
# row `l % 16` of a block of `A`, the `l ÷ 16`-th of them; the same of column `l % 16` of a
# block of `B`; and of column `l % 16` of a block of `C` the 4 elements from row
# `4 * (l ÷ 16)` on (the layouts of AMD's matrix instruction calculator).
const MFMA{K, TA, TC} = MXUConfig{16, 16, K, TA, TC, 64, AMDGPU.ROCBackend}
const Vec{n, T} = NTuple{n, VecElement{T}}

# what an instruction takes as an `R` for the elements `x` of a lane, the first one lowest
@inline pack(::Type{R}, x::Tuple{R}) where {R} = x[1]
@inline pack(::Type{Vec{n, R}}, x::NTuple{n}) where {n, R} =
    ntuple(e -> (@inline; VecElement(reinterpret(R, x[e]))), Val(n))
# the `n` elements of the calling lane, `get(k)` for their places `k` along `K`, from 0
@inline operand(get::F, ::Type{R}, ::Val{n}) where {F, R, n} =
    pack(R, ntuple(e -> (@inline; @inline get(n * (lane() ÷ 16) + e - 1)), Val(n)))

# element types of `A`/`B` and of `C`, their instruction, its `K`, and what it takes
for (TA, TC, name, K, R) in (
        (Float16, Float32, "f32.16x16x16f16", 16, Vec{4, Float16}),
        (AMDGPU.BFloat16, Float32, "f32.16x16x16bf16.1k", 16, Vec{4, Int16}),
        (Float32, Float32, "f32.16x16x4f32", 4, Float32),
    )
    cfg = MFMA{K, TA, TC}
    TA <: Union{Float16, AMDGPU.BFloat16} ||
        @eval mxu_shapes(::AMDGPU.ROCBackend, ::Type{$TA}, ::Type{$TC}) = instructions() === :mfma ? ((16, 16, $K),) : ()
    @eval begin
        @inline mxu_load_a(::$cfg, A, i, j) =
            operand(k -> mxu_get($TA, A, i + lane() % 16, j + k), $R, Val($(K ÷ 4)))
        @inline mxu_load_b(::$cfg, B, i, j) =
            operand(k -> mxu_get($TA, B, i + k, j + lane() % 16), $R, Val($(K ÷ 4)))
        @inline mxu_fill(::$cfg, value) = ntuple(_ -> VecElement(convert($TC, value)), Val(4))
        @inline mxu_muladd(::$cfg, a, b, c) = ccall(
            $"llvm.amdgcn.mfma.$name", llvmcall, Vec{4, $TC},
            ($R, $R, Vec{4, $TC}, Int32, Int32, Int32), a, b, c, 0, 0, 0
        )
    end
end
@inline function mxu_store!(::MFMA, C, i, j, c)
    l = lane()
    for e in 0:3
        mxu_set!(C, i + 4 * (l ÷ 16) + e, j + l % 16, c[e + 1].value)
    end
    return
end

end
