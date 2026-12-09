using ..KernelAbstractions: MXUConfig, mxu_config, mxu_shapes, mxu_shape, mxu_width, mxu_index,
    mxu_count, mxu_blocks, mxu_muladd!, mxu_copyto!, mxu_localmem, mxu_load_a, mxu_load_b, mxu_fill, mxu_muladd,
    mxu_store!, mxu_get, mxu_set!, mxu_eltypes, mxu_instruction, MXU_FUNCTIONS, @context
import Random

# what only the work-items inside the `ndrange` execute, next to the MXU functions
@inline function mxu_statements!(@context, y, padding, x)
    I = @index(Global, Cartesian)
    y[I] = 2 * x[I]
    # not the work-items that pad the workgroup to whole MXUs
    if KI.get_local_id().x > prod(@groupsize())
        padding[1] = true
    end
    return
end

# `C = A * B` with the MXU functions, next to statements that only the work-items inside
# the `ndrange` execute. The grid of the blocks starts at the offsets `origin <= 0` from the first elements,
# so that its first blocks can be partly outside of the matrices, like its last ones.
# (Offsets, which are added: NVIDIA's `ptxas` miscompiles the subtraction of a distance 0.)
@kernel function mxu_mul!(y, padding, @Const(x), C, @Const(A), @Const(B), cfg, origin)
    mxu_statements!(@context, y, padding, x)
    @uniform begin
        M, N, K = mxu_shape(cfg)
        oi, oj, ok = origin
        rows, cols = cld(size(C, 1) - oi, M), cld(size(C, 2) - oj, N)
        for block in (mxu_index(cfg) - 1):mxu_count(cfg):(rows * cols - 1)
            i, j = (block % rows) * M + oi, (block ÷ rows) * N + oj
            c = mxu_fill(cfg, 0)
            for k in ok:K:(size(A, 2) - 1)
                a = mxu_load_a(cfg, A, i + 1, k + 1)
                b = mxu_load_b(cfg, B, k + 1, j + 1)
                c = mxu_muladd(cfg, a, b, c)
            end
            mxu_store!(cfg, C, i + 1, j + 1, c)
        end
    end
end

# `C = A * B` over the blocks of `mxu_blocks`, which the MXUs of any launch share
@kernel function mxu_blocks!(C, @Const(A), @Const(B), cfg)
    @uniform for (i, j) in mxu_blocks(cfg, C)
        c = mxu_fill(cfg, 0)
        for k in 1:mxu_shape(cfg)[3]:size(A, 2)
            c = mxu_muladd(cfg, mxu_load_a(cfg, A, i, k), mxu_load_b(cfg, B, k, j), c)
        end
        mxu_store!(cfg, C, i, j, c)
    end
end

# `C += A * B`, a block of `C` at a time
@kernel function mxu_muladd_blocks!(C, @Const(A), @Const(B), cfg)
    @uniform for (i, j) in mxu_blocks(cfg, C)
        mxu_muladd!(cfg, C, A, B, i, j)
    end
end

# a block of `value`s, which the first MXU of the launch stores to `C[i, j]` and on
@kernel function mxu_block!(C, cfg, value, i, j)
    @uniform if mxu_index(cfg) == 1
        mxu_store!(cfg, C, i, j, mxu_fill(cfg, value))
    end
end

# `C = A * B` like `mxu_mul!`, but with the blocks in shared memory. The work-items of a
# workgroup copy them from and to the matrices, each its share, and the MXUs take them from
# there: they all multiply the same blocks, and take turns at storing the result. The shared
# memory is `trim` smaller than the blocks in every dimension, and that is the step of the
# grid: the elements of a block beyond it are zero, and are not stored.
@kernel function mxu_shared!(y, padding, @Const(x), C, @Const(A), @Const(B), cfg, origin, ::Val{trim}) where {trim}
    mxu_statements!(@context, y, padding, x)
    @uniform begin
        M, N, K = max.(mxu_shape(cfg) .- trim, 1)
        oi, oj, ok = origin
        mxus = cld(prod(@groupsize()), mxu_width(cfg))
        group, mxu = fldmod(mxu_index(cfg) - 1, mxus)
        groups = mxu_count(cfg) ÷ mxus
        rows, cols = cld(size(C, 1) - oi, M), cld(size(C, 2) - oj, N)
    end
    a = @localmem eltype(A) (M, K)
    b = @localmem eltype(B) (K, N)
    c = @localmem eltype(C) (M, N)
    # the workgroups of the launch share the blocks of `C`
    for block in group:groups:(rows * cols - 1)
        @uniform begin
            i, j = (block % rows) * M + oi, (block ÷ rows) * N + oj
            acc = mxu_fill(cfg, 0)
        end
        for k in ok:K:(size(A, 2) - 1)
            @uniform begin
                mxu_copyto!(cfg, a, A, i + 1, k + 1)
                mxu_copyto!(cfg, b, B, k + 1, j + 1)
            end
            @synchronize()
            @uniform acc = mxu_muladd(cfg, mxu_load_a(cfg, a, 1, 1), mxu_load_b(cfg, b, 1, 1), acc)
            # before the shared memory is written again
            @synchronize()
        end
        @uniform mxu == (block ÷ groups + group) % mxus && mxu_store!(cfg, c, 1, 1, acc)
        @synchronize()
        @uniform mxu_copyto!(cfg, C, i + 1, j + 1, c)
        @synchronize()
    end
end

# `C = A * B` with the blocks in shared memory, in which every MXU of a workgroup has its
# own matrices: the workgroup size has to be static.
@kernel function mxu_localmems!(C, @Const(A), @Const(B), cfg)
    @uniform begin
        M, N, K = mxu_shape(cfg)
        mxus = cld(prod(@groupsize()), mxu_width(cfg))
    end
    as = @localmem eltype(A) (M, K, mxus)
    bs = @localmem eltype(B) (K, N, mxus)
    cs = @localmem eltype(C) (M, N, mxus)
    @uniform a, b, c = mxu_localmem(cfg, as), mxu_localmem(cfg, bs), mxu_localmem(cfg, cs)
    for (i, j) in mxu_blocks(cfg, C)
        @uniform acc = mxu_fill(cfg, 0)
        for k in 1:K:size(A, 2)
            @uniform begin
                mxu_copyto!(cfg, a, A, i, k)
                mxu_copyto!(cfg, b, B, k, j)
            end
            @synchronize()
            @uniform acc = mxu_muladd(cfg, mxu_load_a(cfg, a, 1, 1), mxu_load_b(cfg, b, 1, 1), acc)
            @synchronize()
        end
        @uniform mxu_store!(cfg, c, 1, 1, acc)
        @synchronize()
        @uniform mxu_copyto!(cfg, C, i, j, c)
        @synchronize()
    end
end

# Which work-items a launch has: every one of them, its padding included, counts itself as
# a work-item of its MXU.
@kernel function mxu_layout!(seen, count, cfg)
    @uniform begin
        lane = (KI.get_local_id().x - 1) % mxu_width(cfg) + 1
        seen[mxu_index(cfg), lane] += 1
        count[1] = mxu_count(cfg)
    end
end

# the hardware workgroup of a kernel, which depends on whether `cfg` is an MXU configuration
@kernel function mxu_groupsize!(out, cfg)
    @uniform begin
        s = KI.get_local_size()
        out[1], out[2], out[3] = s.x, s.y, s.z
    end
end

# A kernel whose MXU calls `@kernel` doesn't see, in a function that it calls: with
# `unsafe_indices`, all its statements would run on the padding of a launch in whole MXUs.
@inline mxu_hidden(cfg) = (mxu_fill(cfg, 0); 1)
@inline mxu_hidden(::Nothing) = 1
@kernel unsafe_indices = true function mxu_unsafe!(y, cfg)
    i = @index(Global, Linear)
    if i <= length(y)
        y[i] += mxu_hidden(cfg)
    end
end

@kernel function mxu_reduce!(y, @Const(x), cfg)
    i = @index(Global, Linear)
    res = @groupreduce(+, x[i], zero(eltype(y)))
    y[i] = res
end

# The types of the elements of `A` and `B`, and of `C`, that devices have instructions for.
# `BFloat16` is among them if BFloat16s.jl is loaded, which defines its arithmetic.
function mxu_types()
    bfloat16s = Base.PkgId(Base.UUID("ab4f0b2a-ad5b-11e8-123f-65d77653426b"), "BFloat16s")
    bfloat16 = haskey(Base.loaded_modules, bfloat16s) ? ((Base.loaded_modules[bfloat16s].BFloat16, Float32),) : ()
    return ((Float16, Float32), (Float16, Float16), (Float64, Float64), (Int8, Int32), (UInt8, Int32), bfloat16...)
end

# `cfg` with another instruction: none for its software implementation
mxu_with(::MXUConfig{M, N, K, TA, TC, Width}, Instruction) where {M, N, K, TA, TC, Width} =
    MXUConfig{M, N, K, TA, TC, Width, Instruction}()
mxu_software(cfg) = mxu_with(cfg, Nothing)

# An instruction that every device has: it multiplies in software. With it, the blocks of a
# configuration are multiplied in parts on every device, as with the instructions of one.
struct MXUTestInstruction end
const MXUTest{M, N, K, TA, TC, Width} = MXUConfig{M, N, K, TA, TC, Width, MXUTestInstruction}
for f in MXU_FUNCTIONS[1:5]
    @eval @inline KernelAbstractions.$f(cfg::MXUTest, args...) = $f(mxu_software(cfg), args...)
end
# (as if `mxu_config` had made the configurations in parts of it)
KernelAbstractions.mxu_available(::KernelAbstractions.Backend, ::MXUConfig{M, N, K, TA, TC, W, <:MXUTest}) where {M, N, K, TA, TC, W} = true

# another backend, whose instructions no device has
struct MXUOtherBackend <: KernelAbstractions.Backend end

# the configuration that multiplies the blocks of `cfg` in parts of the shape `(m, n, k)`
mxu_in_parts(cfg::MXUConfig{M, N, K, TA, TC, Width}, (m, n, k)) where {M, N, K, TA, TC, Width} =
    mxu_with(cfg, MXUTest{m, n, k, TA, TC, Width})

# the expansion of a `@kernel` with the statements `body`, which checks them
mxu_kernel(body...; args = (:C, :cfg, :cfgs), options...) = macroexpand(
    @__MODULE__,
    :(
        @kernel $((Expr(:(=), option...) for option in options)...) function f($(args...))
            $(body...)
        end
    )
)

# Random matrices `A` (`m×k`) and `B` (`k×n`) for `cfg`, and their product. It is exact in
# any order of the additions: the values are small multiples of 1/64, or small integers,
# also for a `Float16` accumulator, which holds the integers up to 2048.
function mxu_operands(cfg, (m, n, k))
    TA, TC = mxu_eltypes(cfg)
    range, unit = TA <: Unsigned ? (0:8, 1) : TA <: Integer || TC === Float16 ? (-4:4, 1) : (-64:64, 64)
    values(dims...) = TA.(rand(range, dims...) ./ unit)
    A, B = values(m, k), values(k, n)
    return A, B, Float64.(A) * Float64.(B)
end

# `X` as a view into a larger matrix whose other elements are `poison`, and that matrix: the
# MXU functions may not read or write them
function mxu_guarded(AT, X, poison, margin)
    P = fill(convert(eltype(X), poison), size(X) .+ 2 * margin)
    inner = map(n -> (margin + 1):(margin + n), size(X))
    P[inner...] = X
    P = AT(P)
    return view(P, inner...), P
end

# `A * B` for an `m×k` and a `k×n` matrix, with a grid of blocks that starts `origin` before
# their first elements, by default with a launch that has at least an MXU per block of `C`.
# Or one whose `ndrange` has the extents `leading` and then `last`, or an MXU per block if
# that is `nothing`. `static` of the workgroup size and the `ndrange` are those of the kernel.
# With `shared`, the blocks are in shared memory that is as much smaller (see `mxu_shared!`).
function mxu_check(
        b, AT, cfg, dims; origin = (0, 0, 0), leading = nothing, last = nothing,
        workgroupsize = nothing, static = 0, guarded = false, shared = nothing
    )
    (M, N, K), (TA, TC), W = mxu_shape(cfg), mxu_eltypes(cfg), mxu_width(cfg)
    A, B, AB = mxu_operands(cfg, dims)
    if guarded
        # `C` is larger than `A * B`, as if `A` and `B` had more rows and columns of zeros,
        # and around the matrices are values that must not be used
        expected = zeros(TC, size(AB) .+ (M, N))
        expected[axes(AB)...] = AB
        poison, margin = TA <: Integer ? 100 : NaN, max(M, N, K)
        (A, _), (B, _) = mxu_guarded(AT, A, poison, margin), mxu_guarded(AT, B, poison, margin)
        C, result = mxu_guarded(AT, fill(TC(-1), size(expected)), -7, margin)
        expected = mxu_guarded(Array, expected, -7, margin)[2]
    else
        A, B, expected = AT(A), AT(B), AB
        result = C = AT(fill(TC(-1), size(AB)))
    end
    blocks = cld(size(C, 1) + origin[1], M) * cld(size(C, 2) + origin[2], N)
    range = leading === nothing ? (W + 4, 7 * cld(blocks, 7)) :
        (leading..., something(last, cld(blocks * W, prod(leading))))
    x = AT(rand(Float32, range))
    y, padding = AT(zeros(Float32, range)), AT([false])
    args = (y, padding, x, C, A, B, cfg, .-origin)
    kernel, args = shared === nothing ? (mxu_mul!, args) : (mxu_shared!, (args..., Val(shared)))
    if static == 2
        kernel(b, workgroupsize, range)(args...)
    elseif static == 1
        kernel(b, workgroupsize)(args...; ndrange = range)
    else
        kernel(b)(args...; ndrange = range, workgroupsize)
    end
    KernelAbstractions.synchronize(b)
    @test Array(y) == 2 .* Array(x)
    @test Array(padding) == [false]
    @test Array(result) == expected
    return
end

# Launches in which everything has an arbitrary shape: the blocks, the parts they are
# multiplied in, the matrices, the grid of the blocks in them, the `ndrange` and the
# workgroups. The MXUs can be fewer than the blocks of `C`, and more.
function mxu_arbitrary(b, AT, rng, trials)
    hardware = filter(types -> !isempty(mxu_shapes(b, types...)), mxu_types())
    for mode in (:software, :parts, :hardware), _ in 1:trials
        mode == :hardware && isempty(hardware) && continue
        shape = Tuple(rand(rng, 1:40, 3))
        TA, TC = rand(rng, mode == :hardware ? hardware : ((Float32, Float32), (Int8, Int32)))
        cfg = mxu_config(b, TA, TC; shape)
        if mode == :software
            cfg = mxu_software(cfg)
        elseif mode == :parts
            # up to 3 parts in a dimension, or a part of which the blocks only have some
            cfg = mxu_in_parts(cfg, map(s -> rand(rng, cld(s, 3):(s + 2)), shape))
        end
        dims = Tuple(rand(rng, 0:70, 3))
        origin = rand(rng, Bool) ? (0, 0, 0) : map(s -> rand(rng, 0:(s - 1)), shape)
        # an `ndrange` and workgroups of 1 to 3 dimensions
        leading = Tuple(rand(rng, 1:9, rand(rng, 0:2)))
        last = rand(rng, Bool) ? nothing : rand(rng, 1:40)
        extent = (200, 14, 6)[length(leading) + 1]
        workgroupsize = rand(rng, Bool) ? nothing : Tuple(rand(rng, 1:extent, length(leading) + 1))
        static = workgroupsize === nothing ? 0 : rand(rng, 0:2)
        guarded = rand(rng, Bool)
        launch = (; origin, leading, last, workgroupsize, static, guarded)
        @testset "$cfg, $(dims[1])×$(dims[3]) * $(dims[3])×$(dims[2]), $launch" begin
            mxu_check(b, AT, cfg, dims; launch...)
        end
    end
    return
end

# without the warnings for workgroups that aren't whole MXUs, of which the tests have many
struct MXUQuiet{L} <: Base.CoreLogging.AbstractLogger
    logger::L
end
Base.CoreLogging.min_enabled_level(quiet::MXUQuiet) = Base.CoreLogging.min_enabled_level(quiet.logger)
Base.CoreLogging.shouldlog(quiet::MXUQuiet, level, mod, group, id) =
    group ∉ (:mxu_padding, :mxu_software) && Base.CoreLogging.shouldlog(quiet.logger, level, mod, group, id)
Base.CoreLogging.handle_message(quiet::MXUQuiet, args...; options...) =
    Base.CoreLogging.handle_message(quiet.logger, args...; options...)
mxu_testsuite(backend, AT) = Base.CoreLogging.with_logger(MXUQuiet(Base.CoreLogging.current_logger())) do
    mxu_tests(backend, AT)
end

function mxu_tests(backend, AT)
    b = backend()
    shapes = mxu_shapes(b, Float16, Float32)
    default = mxu_shape(mxu_config(b, Float16, Float32))

    @testset "mxu_config" begin
        cfg = mxu_config(b, Float32, Float32; shape = (5, 3, 2))
        @test cfg isa MXUConfig{5, 3, 2, Float32, Float32}
        @test mxu_shape(cfg) == (5, 3, 2)
        @test mxu_width(cfg) isa Int
        @test shapes isa Tuple{Vararg{NTuple{3, Int}}}
        # By default, the blocks have the shape of the first instruction of the device, or
        # 32×32×16 in software. With a `factor`, they are as many times that.
        @test default == first((shapes..., (32, 32, 16)))
        @test mxu_config(b, Float16, Float32; factor = (2, 4)) ===
            mxu_config(b, Float16, Float32; shape = (2, 4, 1) .* default)
        # With instructions for the types, the blocks of any shape are multiplied in parts
        # of the shape of one of them: the first that divides theirs, if there is one.
        # Without, in software.
        multiples = map(shape -> 3 .* shape, shapes)
        @testset "shape $shape" for shape in unique((default, (16, 16, 16), (5, 3, 2), shapes..., multiples...))
            cfg = mxu_config(b, Float16, Float32; shape)
            @test mxu_shape(cfg) == shape
            part = mxu_instruction(cfg)
            if isempty(shapes)
                @test part === Nothing
            else
                @test part <: MXUConfig{M, N, K, Float16, Float32} where {M, N, K}
                divisors = filter(part -> all(iszero, shape .% part), shapes)
                @test mxu_shape(part()) == first((divisors..., first(shapes)))
                @test mxu_width(part()) == mxu_width(cfg)
                @test mxu_instruction(part()) === typeof(b)
            end
        end
        # A message says once that the device has no instruction for the types, and that
        # the MXU functions therefore compute in software, whatever the shape.
        @testset "software message for $TA" for TA in (Float16, Float32)
            expected = isempty(mxu_shapes(b, TA, Float32)) ? ((:info, r"compute in software"),) : ()
            @test_logs expected... (mxu_config(b, TA, Float32), mxu_config(b, TA, Float32; shape = (5, 3, 2)))
        end
    end

    # The functions that a kernel calls throw outside of one, where there are no work-items.
    @testset "outside of a kernel" begin
        cfg, X = MXUConfig{4, 4, 4, Float32, Float32, 32, Nothing}(), zeros(Float32, 4, 4)
        a, c = (Val(:a), X, 1, 1), (0.0f0,)
        @testset "$(first(call))" for call in (
                (mxu_index, cfg), (mxu_count, cfg), (mxu_blocks, cfg, X), (mxu_fill, cfg, 0),
                (mxu_localmem, cfg, zeros(Float32, 4, 4, 1)), (mxu_copyto!, cfg, copy(X), X, 1, 1),
                (mxu_copyto!, cfg, X, 1, 1, copy(X)), (mxu_load_a, cfg, X, 1, 1), (mxu_load_b, cfg, X, 1, 1),
                (mxu_muladd, cfg, a, (Val(:b), X, 1, 1), c), (mxu_store!, cfg, X, 1, 1, c),
                (mxu_muladd!, cfg, copy(X), X, X, 1, 1),
            )
            @test_throws MethodError first(call)(Base.tail(call)...)
        end
    end

    @testset "errors" begin
        uniform, argument = "must be called in a `@uniform` statement", "with an argument of the kernel"
        @testset "$f" for f in MXU_FUNCTIONS
            call = :($f(cfg, C, 1, 1))
            # Only the `@uniform` statements at the top level of a kernel, or directly in
            # control flow with a `@synchronize`, are executed by all work-items of an MXU.
            for stmt in (
                    call, :(c = KernelAbstractions.$f(cfg, C, 1, 1)), :(C[1] > 0 && $call),
                    :(
                        for j in 1:2
                            @uniform $call
                        end
                    ), :(
                        for j in 1:2
                            $call; @synchronize()
                        end
                    ),
                )
                @test_throws uniform mxu_kernel(stmt)
            end
            for stmt in (
                    :(@uniform $call), :(c = @uniform $call), :(@private c = $call),
                    :(
                        @uniform for j in 1:2
                            $call
                        end
                    ), :(
                        for j in 1:2
                            @uniform $call; @synchronize()
                        end
                    ),
                )
                @test mxu_kernel(stmt) isa Expr
            end
            # Without the bounds check, all statements would run on the padding.
            @test_throws "without `unsafe_indices = true`" mxu_kernel(:(@uniform $call); unsafe_indices = true)
            # A kernel is launched in whole MXUs for the `MXUConfig` among its arguments.
            for hidden in (:(cfgs[1]), :(first(cfgs)), :(typeof(cfg)()), :CFG), unsafe_indices in (false, true)
                @test_throws argument mxu_kernel(:(@uniform $f($hidden, C, 1, 1)); unsafe_indices)
            end
        end
        for arg in (:(cfg::MXUConfig), :(@Const(cfg)))
            @test mxu_kernel(:(@uniform mxu_fill(cfg, 0)); args = (:C, arg)) isa Expr
        end
        # the calls in the arguments of a call are checked too
        @test_throws argument mxu_kernel(:(@uniform mxu_store!(cfg, C, 1, 1, mxu_fill(CFG, 0))))
    end

    # In software: the default shape, and other shapes and types, of which the work-items
    # don't hold equally many elements. And in parts: whole ones, and ones that the blocks
    # only have some rows and columns of.
    cfgs = Any[
        mxu_software(mxu_config(b, Float32, Float32)),
        mxu_software(mxu_config(b, Float32, Float32; shape = (5, 3, 2))),
        mxu_software(mxu_config(b, Int8, Int32; shape = (9, 7, 4))),
        mxu_in_parts(mxu_config(b, Float32, Float32; shape = (16, 8, 8)), (8, 4, 4)),
        mxu_in_parts(mxu_config(b, Int8, Int32; shape = (9, 7, 6)), (4, 4, 4)),
    ]
    # On the instructions of the device, for all types it has some for: their shapes, of
    # which the first one is the default. And for the first types that it has: the software
    # implementation of the same, blocks of 2×4 instructions, and shapes that aren't whole
    # parts, or not even one.
    # (the launches with a static workgroup size don't depend on the configuration: those
    # of the first one, and of the first one on instructions)
    extras, statics = true, Any[first(cfgs)]
    for (TA, TC) in mxu_types()
        hardware = mxu_shapes(b, TA, TC)
        # (in software, `BFloat16` is a type like any other)
        TA <: Union{Float16, Float64, Int8, UInt8} ||
            push!(cfgs, mxu_software(mxu_config(b, TA, TC; shape = (5, 3, 2))))
        if !isempty(hardware) && extras
            extras = false
            push!(cfgs, mxu_software(mxu_config(b, TA, TC)), mxu_config(b, TA, TC; factor = (2, 4)))
            push!(statics, mxu_config(b, TA, TC))
            # (and blocks of 2×2×3 of each of the instructions)
            hardware = (hardware..., (20, 12, 24), (5, 3, 2), map(shape -> (2, 2, 3) .* shape, hardware)...)
        end
        for shape in unique(hardware)
            push!(cfgs, mxu_config(b, TA, TC; shape))
        end
    end
    W = mxu_width(first(cfgs))
    sizes(M, N, K) = (
        (1, 1, 1), (M, N, K), (M + 1, N + 1, K + 1), (3M, 2N, 4K), (37, 53, 29),
        (M, N, 0), (0, N, K), (M, 0, K), (0, 0, 0),
    )
    run!(kernel, args...; options...) = (kernel(args...; options...); KernelAbstractions.synchronize(b))

    @testset "$cfg" for cfg in cfgs
        M, N, K = mxu_shape(cfg)
        # matrices of an element, a block, several blocks, whole and not, and without rows or columns
        @testset "$(m)×$(k) * $(k)×$(n)" for (m, n, k) in sizes(M, N, K)
            mxu_check(b, AT, cfg, (m, n, k))
            # Workgroups of any size and shape, which needn't be whole MXUs. The last ones
            # of the last shape cover the `ndrange` exactly: only their padding is outside.
            for workgroupsize in (W, 100, 7, (W ÷ 2 + 2, 3), (W ÷ 2 + 2, 7)), static in 0:(cfg in statics)
                mxu_check(b, AT, cfg, (m, n, k); workgroupsize, static)
            end
            # nothing outside of a matrix is read or written
            mxu_check(b, AT, cfg, (m, n, k); guarded = true)
            mxu_check(b, AT, cfg, (m, n, k); workgroupsize = 7, static = Int(cfg in statics), guarded = true)
        end
        # With the blocks in shared memory, of their size and smaller: in workgroups of an
        # MXU and of several, which the `ndrange` doesn't fill, with an MXU per block, and
        # with fewer workgroups than blocks, whose grid starts before the matrices.
        @testset "shared memory $shared, workgroups of $workgroupsize" for shared in (0, 1), workgroupsize in (W, 100)
            launch = (; shared, workgroupsize, guarded = shared == 1)
            mxu_check(b, AT, cfg, (M + 1, N + 1, K + 1); launch...)
            mxu_check(b, AT, cfg, (37, 53, 29); launch..., origin = (2, 1, 1), leading = (W + 4,), last = 3)
        end
        # With matrices in shared memory for every MXU of a workgroup: workgroups of
        # several MXUs, not whole ones, with an MXU per block, and with fewer than blocks.
        @testset "shared memory per MXU, $mxus MXUs, $(m)×$(k) * $(k)×$(n)" for mxus in (cfg in statics ? (1, 2, 3) : (3,)),
                (m, n, k) in ((M + 1, N + 1, K + 1), (37, 53, 29))
            A, B, AB = mxu_operands(cfg, (m, n, k))
            for ndrange in (cld(m, M) * cld(n, N) * W, 2 * mxus * W - 3)
                C = AT(fill(mxu_eltypes(cfg)[2](-1), m, n))
                run!(mxu_localmems!(b, mxus * W - 5), C, AT(A), AT(B), cfg; ndrange)
                @test Array(C) == AB
            end
        end
    end

    @testset "arbitrary shapes" begin
        mxu_arbitrary(b, AT, Random.Xoshiro(0x006d7875), 12)
    end

    # An element beyond the size of a matrix is a zero like any other, in software and in
    # hardware: its product with an `Inf` is a `NaN`.
    @testset "zeros beyond a matrix, $cfg" for cfg in filter(cfg -> first(mxu_eltypes(cfg)) <: AbstractFloat, cfgs)
        TA, TC = mxu_eltypes(cfg)
        A, B, C = AT(fill(TA(Inf), 1, 1)), AT(ones(TA, 1, 1)), AT(zeros(TC, 2, 2))
        run!(mxu_blocks!(b), C, A, B, cfg; ndrange = W)
        @test isequal(Array(C), TC[Inf NaN; 0 0])
    end

    # A launch warns if it pads the workgroups that were asked for, once per kernel and
    # size: not if these are whole MXUs, of whatever shape, nor if none were asked for, nor
    # for a kernel without a configuration.
    @testset "padding warning" begin
        cfg, out = first(cfgs), AT(zeros(Int, 3))
        warning = (:warn, Regex("is padded from $(W + 1) to $(2W) work-items"))
        function logs(expected, cfg, static, workgroupsize)
            ndrange = workgroupsize isa Tuple ? (2W, 2) : 4W + 1
            launch() = static ? run!(mxu_groupsize!(b, workgroupsize), out, cfg; ndrange) :
                run!(mxu_groupsize!(b), out, cfg; ndrange, workgroupsize)
            launch() # compiles, which can log too
            return @test_logs expected... launch()
        end
        for static in (false, true)
            logs((warning,), cfg, static, W + 1)
            logs((), cfg, static, 2W)
            logs((), cfg, static, (W, 2))
            logs((), 0, static, W + 1)
        end
        logs((), cfg, false, nothing)
        # once per kernel and size
        logger = Test.TestLogger()
        Base.CoreLogging.with_logger(logger) do
            for _ in 1:2, workgroupsize in (W + 1, W + 2)
                run!(mxu_groupsize!(b), out, cfg; ndrange = 4W + 1, workgroupsize)
                run!(mxu_layout!(b), AT(zeros(Int32, 8, W)), AT(zeros(Int, 1)), cfg; ndrange = 4W + 1, workgroupsize)
            end
        end
        @test count(log -> log.group === :mxu_padding, logger.logs) == 4
    end

    # A kernel with `unsafe_indices` can't be launched in whole MXUs, also if `@kernel`
    # doesn't see its MXU calls. Without a configuration, it is launched as before.
    @testset "unsafe_indices" begin
        y = AT(zeros(Int, 3W + 1))
        @test_throws "without `unsafe_indices = true`" mxu_unsafe!(b, W + 1)(y, first(cfgs); ndrange = length(y))
        run!(mxu_unsafe!(b, W + 1), y, nothing; ndrange = length(y))
        @test all(==(1), Array(y))
    end

    # A software block only reads its own elements: the ones beside it needn't be `TA`
    # values. (Blocks whose last rectangles aren't whole, on MXUs of 32 work-items.)
    @testset "beside a software block of $shape" for shape in ((5, 9, 1), (1, 33, 1))
        M, N, K = shape
        A, B = ones(Int32, M + 1, K), ones(Int32, K, N + 1)
        A[M + 1, 1] = B[1, N + 1] = 128
        C = AT(zeros(Int32, M, N))
        run!(mxu_blocks!(b), C, AT(A), AT(B), mxu_software(mxu_config(b, Int8, Int32; shape)); ndrange = W)
        @test Array(C) == fill(K, M, N)
    end

    # NVIDIA's devices of compute capability 7.5 with tensor cores are told by their name
    cuda = Base.get_extension(KernelAbstractions, :CUDACoreExt)
    cuda !== nothing && b isa cuda.CUDABackend && @testset "tensor cores of $name" for (name, expected) in (
            "NVIDIA GeForce RTX 2060" => true, "NVIDIA GeForce RTX 2080 Ti" => true, "NVIDIA TITAN RTX" => true,
            "Quadro RTX 4000" => true, "Tesla T4" => true, "NVIDIA T4" => true,
            "NVIDIA GeForce GTX 1650" => false, "NVIDIA GeForce GTX 1660 Ti" => false, "Quadro T1000" => false,
            "Quadro T2000 with Max-Q Design" => false, "NVIDIA T400" => false, "NVIDIA GeForce MX450" => false,
            "" => false,
        )
        @test cuda.tensor_cores(v"7.5", name) == expected
        # only for 7.5
        @test cuda.tensor_cores(v"7.0", name) && cuda.tensor_cores(v"8.9", name)
    end

    # what would compute something else is an error: swapped blocks, an array that isn't a
    # matrix, and the configuration of another backend
    @testset "misuse" begin
        cfg, X = first(cfgs), zeros(Float32, 2, 2)
        a, b_ = (Val(:a), X, 1, 1), (Val(:b), X, 1, 1) # as the software path loads them
        @test_throws MethodError mxu_muladd(cfg, b_, a, (0.0f0,))
        @test_throws MethodError mxu_get(Float32, zeros(Float32, 2, 2, 2), 1, 1)
        @test_throws MethodError mxu_set!(zeros(Float32, 2, 2, 2), 1, 1, 0)
        @test_throws MethodError mxu_localmem(cfg, X)
        # a matrix in shared memory for every MXU takes a static workgroup size
        @test_throws Exception run!(mxu_localmems!(b), AT(X), AT(X), AT(X), cfg; ndrange = W, workgroupsize = W)
        @test_throws ArgumentError mxu_groupsize!(b)(AT(zeros(Int, 3)), mxu_with(cfg, MXUOtherBackend); ndrange = 1)
        # and an instruction that the device doesn't have, also as that of the parts
        absent = mxu_with(mxu_config(b, Float32, Float32; shape = (7, 5, 3)), typeof(b))
        for cfg in (absent, mxu_with(cfg, typeof(absent)))
            @test_throws ArgumentError mxu_groupsize!(b)(AT(zeros(Int, 3)), cfg; ndrange = 1)
        end
    end

    # matrices of other element types than those of the configuration are converted
    @testset "other element types, $cfg" for cfg in cfgs
        range = Int32(first(mxu_eltypes(cfg)) <: Unsigned ? 0 : -4):Int32(4)
        A, B = rand(range, 20, 9), rand(range, 9, 7)
        C = AT(zeros(KernelAbstractions.supports_float64(b) ? Float64 : Float32, 20, 7))
        run!(mxu_blocks!(b), C, AT(A), AT(B), cfg; ndrange = W)
        @test Array(C) == A * B
    end

    # with `mxu_blocks`, the MXUs of a launch compute all blocks: with fewer, as many, and more
    @testset "mxu_blocks, $cfg" for cfg in cfgs
        (M, N, K), TC = mxu_shape(cfg), last(mxu_eltypes(cfg))
        A, B, AB = mxu_operands(cfg, (2M + 1, 3N, K + 1))
        @testset "$mxus MXUs" for mxus in (1, 6, 9, 20)
            C = AT(fill(TC(-1), size(AB)))
            run!(mxu_blocks!(b), C, AT(A), AT(B), cfg; ndrange = mxus * W, workgroupsize = W)
            @test Array(C) == AB
            # `mxu_muladd!` is the same for a block, added to what `C` has
            run!(mxu_muladd_blocks!(b), C, AT(A), AT(B), cfg; ndrange = mxus * W, workgroupsize = W)
            @test Array(C) == 2 .* AB
        end
    end

    # A block is all that `mxu_store!` writes, and all of it also in a launch of a single
    # work-item: the ones that pad it to an MXU store their elements.
    @testset "a block of a value, $cfg" for cfg in cfgs
        (M, N, _), TC = mxu_shape(cfg), last(mxu_eltypes(cfg))
        C = AT(fill(TC(-1), M + 3, N + 4))
        run!(mxu_block!(b), C, cfg, 3, 2, 3; ndrange = 1)
        @test Array(C) == [i in 2:(M + 1) && j in 3:(N + 2) ? 3 : -1 for i in 1:(M + 3), j in 1:(N + 4)]
    end

    # only kernels with MXU functions are launched in whole MXUs, on a 1-D grid
    @testset "hardware workgroup of $workgroupsize" for workgroupsize in (7, (W ÷ 2 + 2, 3))
        ndrange = (W + 4, 7)
        function launched(cfg)
            out = AT(zeros(Int, 3))
            run!(mxu_groupsize!(b, workgroupsize), out, cfg; ndrange)
            return Tuple(Array(out))
        end
        @test launched(first(cfgs)) == (cld(prod(workgroupsize), W) * W, 1, 1)
        @test prod(launched(nothing)) == prod(workgroupsize)

        # these are `mxu_count` MXUs, which have all their work-items, and no others
        groups = prod(cld.(ndrange, (workgroupsize..., 1)[1:2]))
        mxus = groups * cld(prod(workgroupsize), W)
        seen, count = AT(zeros(Int32, mxus + 2, W)), AT(zeros(Int, 1))
        run!(mxu_layout!(b, workgroupsize), seen, count, first(cfgs); ndrange)
        @test Array(count) == [mxus]
        @test Array(seen) == [i <= mxus for i in 1:(mxus + 2), _ in 1:W]
    end

    # the collectives need workgroups of whole MXUs
    @testset "with a collective" begin
        x, y = AT(ones(Float32, 4W)), AT(zeros(Float32, 4W))
        run!(mxu_reduce!(b, 2W), y, x, first(cfgs); ndrange = length(x))
        @test all(==(2W), Array(y))
        W > 1 && @test_throws ArgumentError mxu_reduce!(b, 2W + 1)(y, x, first(cfgs); ndrange = length(x))
    end

    return
end
