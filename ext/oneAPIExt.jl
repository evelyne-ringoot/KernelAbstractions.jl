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

# oneAPI.jl reports the instruction where it is supported. A unit spans the width the backend
# suggests: on Xe-HPC, two of the instruction's 16-lane sub-groups, which share A.
shapes() = oneAPI.subgroup_matrix_shapes(oneAPI.device(), Float16, Float32)
mxu_shapes(b::oneAPIBackend, ::Type{Float16}, ::Type{Float32}) = map(s -> (s[1], first(KI.sub_group_sizes(b)), s[3]), shapes())

@inline mxu_operand(::XMX, ::Val{:a}, lane) = MXURegisterLayout(Float16, MXUVec{8, Int16}, MXUColumn(lane % Int32(16)))
@inline mxu_operand(::XMX, ::Val{:b}, lane) = MXURegisterLayout(Float16, MXUVec{8, Int32}, MXUColumn(lane))
@inline mxu_operand(::XMX, ::Val{:c}, lane) = MXURegisterLayout(Float32, MXUVec{8, Float32}, MXUColumn(lane))
# A holds FP16 bit patterns and B holds FP16 pairs in 32-bit words.
@inline mxu_muladd(::XMX, a, b, c) = oneAPI.sub_group_f16_f16_matrix_mad_k16(a, b, c)

# Each register is a column, which KA reads from dense device memory with one vector load.
@inline mxu_dense(X::oneAPI.Const) = mxu_dense(X.a)
@inline mxu_dense(X::oneDeviceMatrix{T}) where {T} = MXUDense(pointer(X), sizeof(T) * size(X, 1), size(X))

## Compilation

# A kernel launched with a workspace is compiled for the 16 lanes of `dpas`. The second
# method resolves an ambiguity with KA's method for static workgroup sizes.
width() = isempty(shapes()) ? (;) : (; sub_group_size = 16)
KA.compiler_options(::KA.Kernel{oneAPIBackend}, ::KA.MXULaunch) = width()
KA.compiler_options(::KA.Kernel{oneAPIBackend, <:KA.StaticSize, <:KA._Size}, ::KA.MXULaunch) = width()

end
