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
@inline mxu_operand(::SoftMXU{W, TA}, ::Val{:a}, lane) where {W, TA} = MXURegisterLayout(TA, TA, _ -> (lane, 0))
@inline mxu_operand(::SoftMXU{W, TA}, ::Val{:b}, lane) where {W, TA} = MXURegisterLayout(TA, TA, _ -> (0, 0))
@inline mxu_operand(::SoftMXU{W, TA, TC}, ::Val{:c}, lane) where {W, TA, TC} = MXURegisterLayout(TC, TC, _ -> (lane, 0))
@inline mxu_muladd(::SoftMXU{W, TA, TC}, a, b, c) where {W, TA, TC} = c + convert(TC, a) * convert(TC, b)

# The `LaneMXU` methods of mxu_lane.jl, with `@inline` instead of `@late_inline`: POCL vectorizes
# software pieces better when Julia inlines them (512², 8×8 workgroup, 32×32 tile, factor 2×2:
# 261 ms inlined, 483 ms otherwise). Change both copies together.
const SoftLane = LaneMXU{M, N, K, TA, TC, W, <:SoftMXU} where {M, N, K, TA, TC, W}
@inline mxu_load_a(cfg::SoftLane, A, i, j) = mxu_map_fragments(mxu_load_a, cfg, A, i, j, Val((1, 3)))
@inline mxu_load_b(cfg::SoftLane, B, i, j) = mxu_map_fragments(mxu_load_b, cfg, B, i, j, Val((3, 2)))
@inline mxu_load_c(cfg::SoftLane, C, i, j) = mxu_map_fragments(mxu_load_c, cfg, C, i, j, Val((1, 2)))
@inline mxu_store!(cfg::SoftLane, C, i, j, c) = (mxu_map_fragments(mxu_store!, cfg, C, i, j, Val((1, 2)), c); nothing)
# `mxu_load_operand` stays `@late_inline`: it sees only the register layout, which native scalar
# registers share, and a method for that layout would be ambiguous with its dense-array methods.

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
