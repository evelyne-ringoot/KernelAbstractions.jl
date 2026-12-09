###
# MXUs: matrix multiply-accumulate on the matrix-multiply units that some devices have
# (NVIDIA's tensor cores, AMD's WMMA and MFMA), and in software everywhere else. This file
# is what all kinds of matrix units share: the configuration, the functions and their
# checks, and, for a kernel that handles itself that a workgroup isn't an MXU, which MXU of
# `mxu_width(cfg)` work-items a work-item belongs to (`mxu_index`, `mxu_count`).
# mxu_thread.jl has the units of today, and mxu_blocks.jl handles for the kernel which
# blocks each MXU computes.
###

"""
    MXUConfig{M, N, K, TA, TC, Width, Instruction}

How the MXU functions compute `C + A * B` for blocks of matrices. Created on the host by
[`mxu_config`](@ref) and passed to the kernel as an argument, which is then launched in
[whole MXUs](@ref mxu_rules): a workgroup size that isn't a multiple of `Width` is padded,
with a warning.

- `M`, `N`, `K`: [`mxu_muladd`](@ref) multiplies an `M×K` block of `A` with a `K×N` block of
  `B` into an `M×N` block of `C`. This is the shape that was asked for; the one the hardware
  requires is that of `Instruction`.
- `TA`, `TC`: the types in which the elements of `A` and `B`, and of `C`, are computed.
- `Width`: the consecutive work-items that form an MXU and hold a block together: a
  sub-group of the device (a warp of 32 threads on NVIDIA GPUs), 32 without sub-groups.
- `Instruction`: what multiplies the blocks.
    - `Nothing`: Julia code in which every work-item computes the elements it holds of the
      block of `C`, [in software](@ref mxu_software).
    - an `MXUConfig` type: a device instruction of that shape (see [`mxu_shapes`](@ref)), as
      many as cover the block: 2×4 of `(16, 8, 16)` for `(32, 32, 16)`, one for its own shape.
    - a backend type: the instruction itself. Only backends implement these.
"""
struct MXUConfig{M, N, K, TA, TC, Width, Instruction} end

# public, but not exported
@static if VERSION >= v"1.11"
    eval(
        Expr(
            :public, :MXUConfig, :mxu_config, :mxu_shapes, :mxu_shape, :mxu_width, :mxu_index,
            :mxu_count, :mxu_blocks, :mxu_muladd!, :mxu_load_a, :mxu_load_b, :mxu_fill,
            :mxu_muladd, :mxu_store!, :mxu_copyto!, :mxu_localmem
        )
    )
end

"""
    mxu_config(backend, TA, TC; factor = (1, 1, 1))::MXUConfig
    mxu_config(backend, TA, TC; shape)::MXUConfig

The [`MXUConfig`](@ref) that multiplies blocks of `TA` values into blocks of `TC` values on
the active device: with its instructions for these types ([`mxu_shapes`](@ref)), or in
software if it has none, which an `@info` message of the group `:mxu_software` says once
per backend and pair of types.

- Default: blocks of the shape of the first of these instructions, which the hardware
  requires; in software, where nothing requires a shape, `(32, 32, 16)`.
- `factor = (2, 4)`: blocks 2 such instructions high and 4 wide; a third entry is the depth
  along `K`. The instructions share the operands of the block, which can be faster: measure
  it.
- `shape = (M, N, K)`: any shape, multiplied with as many instructions as cover it, of the
  first shape that divides it, or else of the first shape. Not together with `factor`.
"""
function mxu_config(
        backend::Backend, ::Type{TA}, ::Type{TC}; factor::Tuple{Vararg{Int}} = (),
        shape::Union{NTuple{3, Int}, Nothing} = nothing
    ) where {TA, TC}
    zero(TC) + zero(TC) * zero(TC) isa TC ||
        throw(ArgumentError("the sums and products of `TC` values have to be `TC` values, which those of $TC aren't"))
    shapes = mxu_shapes(backend, TA, TC)
    isempty(shapes) && @info(
        "The MXU functions compute in software for `$TA` → `$TC` on `$(typeof(backend))`: " *
            "its active device reports no matrix instruction for these element types.",
        maxlog = 1, _id = (typeof(backend), TA, TC), _group = :mxu_software
    )
    shape = mxu_block_shape(first((shapes..., (32, 32, 16))), factor, shape) # mxu_blocks.jl
    Width = KI.supports_subgroups(backend) ? KI.sub_group_size(backend) : 32
    part = findfirst(part -> all(iszero, shape .% part), shapes)
    Instruction = isempty(shapes) ? Nothing :
        MXUConfig{shapes[something(part, 1)]..., TA, TC, Width, typeof(backend)}
    return MXUConfig{shape..., TA, TC, Width, Instruction}()
end

"""
    mxu_shapes(backend, TA, TC)

The shapes `(M, N, K)` of the instructions with which the active device multiplies blocks of
`TA` values into a block of `TC` values, the default first. `()` without such instructions:
the MXU functions then compute [in software](@ref mxu_software).

!!! note
    To use the instructions of its devices, a backend **must** implement this for the active
    device (`()` for one without them), and for each shape it returns [`mxu_load_a`](@ref),
    [`mxu_load_b`](@ref), [`mxu_fill`](@ref), [`mxu_muladd`](@ref) and [`mxu_store!`](@ref)
    for `MXUConfig{M, N, K, TA, TC, KI.sub_group_size(backend), typeof(backend)}`. The
    consecutive work-items of a sub-group call them; they **must** access the matrices with
    [`mxu_get`](@ref) and [`mxu_set!`](@ref).
"""
mxu_shapes(::Backend, ::Type, ::Type) = ()

"""
    mxu_shape(cfg::MXUConfig)

The shape `(M, N, K)` of the blocks of `cfg`.
"""
mxu_shape(::MXUConfig{M, N, K}) where {M, N, K} = (M, N, K)

"""
    mxu_width(cfg::MXUConfig)::Int

The number of work-items of an MXU of `cfg`.
"""
mxu_width(::MXUConfig{M, N, K, TA, TC, Width}) where {M, N, K, TA, TC, Width} = Width

mxu_eltypes(::MXUConfig{M, N, K, TA, TC}) where {M, N, K, TA, TC} = (TA, TC)
mxu_instruction(::MXUConfig{M, N, K, TA, TC, Width, Instruction}) where {M, N, K, TA, TC, Width, Instruction} =
    Instruction

"""
    mxu_index(cfg::MXUConfig)::Int

The 1-based index of the MXU of the calling work-item among the [`mxu_count`](@ref) MXUs of
the launch, counted workgroup by workgroup.
"""
@inline mxu_index(cfg::MXUConfig) =
    (KI.get_group_id().x - 1) * (KI.get_local_size().x ÷ mxu_width(cfg)) +
    (KI.get_local_id().x - 1) ÷ mxu_width(cfg) + 1

"""
    mxu_count(cfg::MXUConfig)::Int

The number of MXUs of the launch.
"""
@inline mxu_count(cfg::MXUConfig) =
    KI.get_num_groups().x * (KI.get_local_size().x ÷ mxu_width(cfg))

"""
    mxu_load_a(cfg::MXUConfig, A::AbstractMatrix, i, j)

Load the `M×K` block of `A` that starts at `A[i, j]`, for [`mxu_muladd`](@ref).

- Elements are `convert`ed to `TA`: a `Float64` too large for a `Float16` becomes `Inf`.
- Elements beyond the size of `A` are zeros (which, like any zero, make a `NaN` of an
  `Inf`), so `A` needn't consist of whole blocks.
- `A` is any matrix on the device, e.g. a kernel argument or a [`@localmem`](@ref); it must
  not be written to while the block is in use.

Like all MXU functions, it has to be [executed by all work-items of an MXU](@ref mxu_rules).
"""
function mxu_load_a end

"""
    mxu_load_b(cfg::MXUConfig, B::AbstractMatrix, i, j)

Load the `K×N` block of `B` that starts at `B[i, j]`, like [`mxu_load_a`](@ref).
"""
function mxu_load_b end

"""
    mxu_fill(cfg::MXUConfig, value)

An `M×N` block of `TC` values that are all `value`, e.g. `0` to start accumulating with
[`mxu_muladd`](@ref).
"""
function mxu_fill end

"""
    mxu_muladd(cfg::MXUConfig, a, b, c)

The block `c + a * b`, for blocks from [`mxu_load_a`](@ref), [`mxu_load_b`](@ref) and
[`mxu_fill`](@ref) or `mxu_muladd`. Hardware and software can round differently.
"""
function mxu_muladd end

"""
    mxu_store!(cfg::MXUConfig, C::AbstractMatrix, i, j, c)

Store the `M×N` block `c` to `C` from `C[i, j]` on, except its elements beyond the size of
`C`.
"""
function mxu_store! end

## checks

# whether the active device of `b` can run `cfg`: in software, or as `mxu_config` makes it
mxu_available(b::Backend, cfg::MXUConfig) = mxu_instruction(cfg) === Nothing ||
    !isempty(mxu_shapes(b, mxu_eltypes(cfg)...)) &&
    cfg === mxu_config(b, mxu_eltypes(cfg)...; shape = mxu_shape(cfg))

# Whether a kernel was defined with `unsafe_indices = true`, with which all its statements
# would run on the padding of a launch in whole MXUs. `@kernel` only sees the MXU calls in
# its body, not those of the functions it calls: like `uses_collectives`, this is a method
# that it adds to the function of such a kernel, with its first method.
struct UnsafeIndicesQuery end
unsafe_indices(f) = applicable(f, UnsafeIndicesQuery())

# `@kernel` errors with `message` for a call of these in `expr` that isn't `valid`, and
# returns whether there is a call. All work-items of an MXU must execute them, padding
# included. That takes a top-level `@uniform` statement (see `split`), a kernel argument as
# configuration (it pads the launch), and the bounds check (it keeps the other statements
# off the padding, see `__kernel`).
const MXU_FUNCTIONS =
    (:mxu_load_a, :mxu_load_b, :mxu_fill, :mxu_muladd, :mxu_store!, :mxu_copyto!, :mxu_muladd!)
function check_mxu(valid, expr, message)
    expr isa Expr || return false
    found = isexpr(expr, :call) && callee_name(expr) in MXU_FUNCTIONS
    found && !valid(expr) && error("`$(callee_name(expr))` $message, found `$expr`")
    for arg in expr.args
        found |= check_mxu(valid, arg, message)
    end
    return found
end
