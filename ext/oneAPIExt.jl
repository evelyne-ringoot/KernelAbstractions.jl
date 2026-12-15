module oneAPIExt

# Intel Xe-HPC implements the workgroup tile update with XMX register fragments.

import KernelAbstractions as KA
import KernelAbstractions: MXUConfig, MXURegisterLayout, MXUColumn, MXUDense, MXUVec, mxu_dense, mxu_shapes,
    mxu_operand, mxu_muladd
import KernelInterface as KI
import oneAPI, SPIRVIntrinsics
using oneAPI: oneAPIBackend, oneDeviceMatrix, oneL0

KA.fold_threshold(::oneAPIBackend) = 16

## dpas sub-group register fragments

# One `dpas` accumulates an 8×16×16 product on a sub-group of 16 lanes. Each lane holds its
# column of A, B and C. A unit of W lanes is W ÷ 16 sub-groups side by side that share A.
const XMX{W} = MXUConfig{8, W, 16, Float16, Float32, W, oneAPIBackend}
const DPAS = Val(Symbol("_Z45__spirv_SubgroupMatrixMultiplyAccumulateINTELiDv8_sDv8_iDv8_fi"))

# Graphics IP 12.60 is Xe-HPC (Data Center GPU Max), the device this layout was validated on.
function xmx()
    ip = something(oneL0.ip_version(oneAPI.device()), 0)
    return !oneL0.LTS[] && (ip >> 22, (ip >> 14) & 0xff) == (12, 60)
end
mxu_shapes(b::oneAPIBackend, ::Type{Float16}, ::Type{Float32}) = xmx() ? ((8, KI.sub_group_size(b), 16),) : ()

# A 32-bit lane keeps the column address of a vector load in 32-bit arithmetic.
@inline KA.mxu_lane(::XMX{W}) where {W} = (KI.get_local_id(Int32).x - Int32(1)) % Int32(W)
@inline mxu_operand(::XMX, ::Val{:a}, lane) = MXURegisterLayout(Float16, MXUVec{8, Int16}, MXUColumn(lane % Int32(16)))
@inline mxu_operand(::XMX, ::Val{:b}, lane) = MXURegisterLayout(Float16, MXUVec{8, Int32}, MXUColumn(lane))
@inline mxu_operand(::XMX, ::Val{:c}, lane) = MXURegisterLayout(Float32, MXUVec{8, Float32}, MXUColumn(lane))
# The operands are K, A as FP16 bit patterns, B as FP16 pairs in 32-bit words, C, and the
# flags naming both packed FP16 formats.
@inline mxu_muladd(::XMX, a, b, c) =
    SPIRVIntrinsics.convergent_builtin(DPAS, MXUVec{8, Float32}, Int32(16), a, b, c, Int32(0x0c00))

# Each register is a column, which KA reads from dense device memory with one vector load.
@inline mxu_dense(X::oneAPI.Const) = mxu_dense(X.a)
@inline mxu_dense(X::oneDeviceMatrix{T}) where {T} = MXUDense(pointer(X), sizeof(T) * size(X, 1), size(X))

## Compilation

# oneAPI.jl compiles KernelInterface kernels for its widest sub-group and without the SPIR-V
# extension of `dpas`. A kernel launched with a workspace is compiled here for 16 lanes.
const Workspace = KA.CompilerMetadata{<:Any, <:Any, <:Any, <:Any, <:Any, <:KA.MXULaunch}
function KI.kernel_function(b::oneAPIBackend, f::F, tt::Type{<:Tuple{Workspace, Vararg}}; name = nothing, kwargs...) where {F}
    xmx() || return invoke(KI.kernel_function, Tuple{oneAPIBackend, F, Type}, b, f, tt; name, kwargs...)
    extensions = oneAPI.compiler_config(oneAPI.device()).target.extensions * ",+SPV_INTEL_subgroup_matrix_multiply_accumulate"
    host = oneAPI.zefunction(oneAPI.kernel_convert(f), tt; name, b.always_inline, kwargs..., sub_group_size = 16, extensions)
    kernel = oneAPI.oneAPIKernels.oneAPIKernel(f, host)
    return KI.Kernel{oneAPIBackend, typeof(kernel)}(b, kernel)
end

end
