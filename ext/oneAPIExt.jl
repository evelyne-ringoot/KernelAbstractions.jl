module oneAPIExt

# Intel Xe-HPC implements the workgroup tile update with XMX register fragments.

import KernelAbstractions as KA
import KernelAbstractions: MXUConfig, MXURegisterLayout, MXUColumn, MXUDense, MXUVec, mxu_dense, mxu_shapes,
    mxu_operand, mxu_muladd
import KernelInterface as KI
import oneAPI
using oneAPI: oneAPIBackend, oneDeviceMatrix

KA.fold_threshold(::oneAPIBackend) = 16

## dpas sub-group register fragments

# One `dpas` accumulates an 8×16×16 product on a sub-group of 16 lanes. Each lane holds its
# column of A, B and C. A unit of W lanes is W ÷ 16 sub-groups side by side that share A.
const XMX{W} = MXUConfig{8, W, 16, Float16, Float32, W, oneAPIBackend}

# oneAPI.jl reports the instruction where it is supported. A unit spans the backend's sub-group.
shapes() = oneAPI.subgroup_matrix_shapes(oneAPI.device(), Float16, Float32)
mxu_shapes(b::oneAPIBackend, ::Type{Float16}, ::Type{Float32}) = map(s -> (s[1], KI.sub_group_size(b), s[3]), shapes())

@inline mxu_operand(::XMX, ::Val{:a}, lane) = MXURegisterLayout(Float16, MXUVec{8, Int16}, MXUColumn(lane % Int32(16)))
@inline mxu_operand(::XMX, ::Val{:b}, lane) = MXURegisterLayout(Float16, MXUVec{8, Int32}, MXUColumn(lane))
@inline mxu_operand(::XMX, ::Val{:c}, lane) = MXURegisterLayout(Float32, MXUVec{8, Float32}, MXUColumn(lane))
# A holds FP16 bit patterns and B holds FP16 pairs in 32-bit words.
@inline mxu_muladd(::XMX, a, b, c) = oneAPI.sub_group_f16_f16_matrix_mad_k16(a, b, c)

# Each register is a column, which KA reads from dense device memory with one vector load.
@inline mxu_dense(X::oneAPI.Const) = mxu_dense(X.a)
@inline mxu_dense(X::oneDeviceMatrix{T}) where {T} = MXUDense(pointer(X), sizeof(T) * size(X, 1), size(X))

## Compilation

# A kernel launched with a workspace is compiled for the 16 lanes of `dpas`. A workgroup of up
# to 512 work-items, the limit with 256 registers per thread, gets them, so that the areas spill
# less. They need oneAPI.jl's `register_file` option, until its release from the branch
# `er/register-file` of github.com/evelyne-ringoot/oneAPI.jl; without it, kernels keep 128.
# The second method resolves an ambiguity with KA's method for static workgroup sizes.
const large_registers = hasfield(oneAPI.oneAPICompilerParams, :register_file) ? (; register_file = :large) : (;)
# A work-item holds one 32-bit lane of each register.
KA.mxu_registers(::oneAPIBackend) = isempty(large_registers) ? 128 : 256
width(::KA.MXULaunch{T, W, C, Items}) where {T, W, C, Items} =
    isempty(shapes()) ? (;) : (; sub_group_size = 16, (Items <= 512 ? large_registers : (;))...)
KA.compiler_options(::KA.Kernel{oneAPIBackend}, launch::KA.MXULaunch) = width(launch)
KA.compiler_options(::KA.Kernel{oneAPIBackend, <:KA.StaticSize, <:KA._Size}, launch::KA.MXULaunch) = width(launch)

end
