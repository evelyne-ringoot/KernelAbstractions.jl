module AMDGPUExt

import KernelAbstractions
import KernelAbstractions: MXUConfig, MXURegisterLayout, MXUVec, mxu_shapes, mxu_operand, mxu_muladd
import AMDGPU
import AMDGPU.Device.WMMA_RDNA3 as WMMA
import AMDGPU.Device.MFMA_CDNA as MFMA

KernelAbstractions.fold_threshold(::AMDGPU.ROCBackend) = 16
KernelAbstractions.mxu_software_type(::AMDGPU.ROCBackend, ::Type{AMDGPU.BFloat16}) = true

# RDNA 3 WMMA and CDNA 2–4 MFMA both produce a 16×16 tile. Wave width
# distinguishes the two register layouts after the host selects the instruction.
const AMDMXU{K, TA, TC, W} = MXUConfig{16, 16, K, TA, TC, W, AMDGPU.ROCBackend}
const WMMAConfig{K, TA, TC} = AMDMXU{K, TA, TC, 32}
const MFMAConfig{K, TA, TC} = AMDMXU{K, TA, TC, 64}
@inline KernelAbstractions.mxu_lane(::AMDMXU) = unsafe_trunc(Int32, AMDGPU.Device.activelane())

# Match both the architecture and the wavefront size of the compiled kernel.
function instruction_family()
    dev = AMDGPU.device()
    arch, width = AMDGPU.HIP.gcn_arch(dev), AMDGPU.HIP.wavefrontsize(dev)
    startswith(arch, "gfx11") && width == 32 && return WMMAConfig
    return startswith(arch, r"gfx9(0a|4|5)") && width == 64 ? MFMAConfig : nothing
end
mxu_shapes(::AMDGPU.ROCBackend, TA::Type, TC::Type) = instruction_shapes(instruction_family(), TA, TC)
# CDNA 2–4 give a lane 256 vector and 256 accumulation registers, other GPUs 256 vector registers.
KernelAbstractions.mxu_registers(::AMDGPU.ROCBackend) = instruction_family() === MFMAConfig ? 512 : 256
instruction_shapes(family, TA, TC) = ()

# AMDGPU.jl wraps WMMA and MFMA registers in fragment types at the instruction boundary.
for (multiply, I, n) in ((:wmma, :WMMA, 16), (:mfma, :MFMA, 4))
    @eval @inline $multiply(a::MXUVec{$n, T}, b, c) where {T} =
        $I.mma($I.FragmentA{T}(a), $I.FragmentB{T}(b), $I.FragmentC_F32(c)).data
end
# FP32 MFMA holds one value per lane: a fragment of a 16×4 A and of a 4×16 B.
@inline mfma(a::Float32, b::Float32, c) =
    MFMA.mma(MFMA.FragmentA_F32((VecElement(a),)), MFMA.FragmentB_F32((VecElement(b),)), MFMA.FragmentC_F32(c)).data

# Each row registers one supported shape, the lane's A/B layout and its multiply.
# Each set of 16 lanes advances by one register operand along K. WMMA already
# holds all K values, so the second set reads the same slice as the first.
for (family, TA, TC, multiply, K, R) in (
        (WMMAConfig, Float16, Float32, wmma, 16, MXUVec{16, Float16}),
        (WMMAConfig, AMDGPU.BFloat16, Float32, wmma, 16, MXUVec{16, Int16}),
        (MFMAConfig, Float16, Float32, mfma, 16, MXUVec{4, Float16}),
        (MFMAConfig, AMDGPU.BFloat16, Float32, mfma, 16, MXUVec{4, Int16}),
        (MFMAConfig, Float32, Float32, mfma, 4, Float32),
    )
    cfg, count = family{K, TA, TC}, sizeof(R) ÷ sizeof(TA)
    @eval begin
        instruction_shapes(::Type{$family}, ::Type{$TA}, ::Type{$TC}) = ((16, 16, $K),)
        @inline function mxu_operand(::$cfg, ::Val{:a}, lane)
            k = (lane ÷ 16 * $count) % $K
            return MXURegisterLayout($TA, $R, e -> (lane % 16, k + e))
        end
        @inline mxu_muladd(::$cfg, a, b, c) = $multiply(a, b, c)
    end
end

# WMMA interleaves the output rows of two lanes; MFMA assigns four consecutive rows.
@inline mxu_operand(::WMMAConfig{K, TA, TC}, ::Val{:c}, lane) where {K, TA, TC} =
    MXURegisterLayout(TC, MXUVec{8, TC}, e -> (2e + lane ÷ 16, lane % 16))
@inline mxu_operand(::MFMAConfig{K, TA, TC}, ::Val{:c}, lane) where {K, TA, TC} =
    MXURegisterLayout(TC, MXUVec{4, TC}, e -> (4 * (lane ÷ 16) + e, lane % 16))

end
