###
# Software fallback for workgroup matrix multiply-accumulate
#
# When the backend has no native matrix instruction for a supported precision pair,
# this file implements C += A * B with ordinary arithmetic on the selected device.
# It defines each lane's loads, multiply-add and store, and the host-side precision
# check. The workgroup tile assignment and loop over K live in mxu_workgroup.jl.
###

"""
    SoftMXU{W, TA, TC}

A scalar configuration implementing the fragment operations used by the workgroup
loop. It lets the fallback reuse the same tile assignment, bounds checks and C updates.

One step updates `W` rows of one column for one K index. Each of the `W` lanes reads
its own `A[row, k]` and the common `B[k, col]`. It reads the inputs as `TA`, converts
them to `TC`, and adds their product to its running C value. The two occurrences of `W`
in `MXUConfig` describe the row count and the lane count. `Nothing` selects scalar
arithmetic. The type describes the step and carries no matrix data.
"""
const SoftMXU{W, TA, TC} = MXUConfig{W, 1, 1, TA, TC, W, Nothing}
@inline mxu_row(cfg::SoftMXU, i) = i + (KI.get_local_id().x - 1) % mxu_width(cfg)
@inline mxu_operand(cfg::SoftMXU{W, TA}, ::Val{:a}) where {W, TA} = MXURegisterLayout(TA, TA, _ -> (mxu_row(cfg, 0), 0))
@inline mxu_operand(::SoftMXU{W, TA}, ::Val{:b}) where {W, TA} = MXURegisterLayout(TA, TA, _ -> (0, 0))
@inline mxu_load_c(cfg::SoftMXU{W, TA, TC}, C, i, j) where {W, TA, TC} = mxu_get(TC, C, mxu_row(cfg, i), j)
@inline mxu_muladd(::SoftMXU{W, TA, TC}, a, b, c) where {W, TA, TC} = c + convert(TC, a) * convert(TC, b)
@inline mxu_store!(cfg::SoftMXU, C, i, j, c) = mxu_set!(C, mxu_row(cfg, i), j, c)

# Scalar arithmetic available in device code. Backends can enable extra scalar types or
# specialize a pair when its conversion or multiplication has device-specific restrictions.
mxu_software_type(backend, T) = T in (Bool, Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Float16, Float32)
mxu_software_type(backend, ::Type{Float64}) = KI.supports_float64(backend)
mxu_software_type(backend, ::Type{Complex{T}}) where {T} = mxu_software_type(backend, T)

"""
    mxu_supports_software(backend, TA, TC)

Can the device run the scalar fallback with input type `TA` and accumulator type `TC`?
Both types need device arithmetic. Complex inputs need a complex accumulator, and
Boolean components widen to integers on addition. A backend can specialize a pair
when its scalar conversions or arithmetic have further requirements.
"""
function mxu_supports_software(backend, TA, TC)
    TA <: Complex && !(TC <: Complex) && return false
    TC in (Bool, Complex{Bool}) && return false
    return mxu_software_type(backend, TA) && mxu_software_type(backend, TC)
end
