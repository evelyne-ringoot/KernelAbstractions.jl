# Exercise the same workgroup tile contract on every backend in the KA testsuite.
using KernelAbstractions: mxu_load!, mxu_muladd!, mxu_store!, mxu_synchronize, mxu_shape, mxu_width, mxu_index, mxu_count
import Random

# Add A * B to c, one declared K of A and B at a time. Each step keeps the axes of its region,
# so a region within the declared K is loaded as one view of it. An empty K still adds once.
@inline workgroup_mxu_k(X, d, s, K) =
    Base.IdentityUnitRange((firstindex(X, d) + s * K):min(firstindex(X, d) + (s + 1) * K - 1, lastindex(X, d)))
@inline function workgroup_mxu_accumulate!(a, b, c, A, B)
    K = mxu_shape(c)[3]
    for s in 0:(max(cld(max(size(A, 2), size(B, 1)), K), 1) - 1)
        mxu_load!(a, view(A, :, workgroup_mxu_k(A, 2, s, K)))
        mxu_load!(b, view(B, workgroup_mxu_k(B, 1, s, K), :))
        mxu_muladd!(c, a, b)
    end
    return nothing
end

# One product: put C in, add A * B and write C back.
@inline function workgroup_mxu_update!(a, b, c, C, A, B)
    mxu_load!(c, C)
    workgroup_mxu_accumulate!(a, b, c, A, B)
    mxu_store!(C, c)
    return nothing
end

# The caller chooses two unrelated rectangles of the output, then supplies two K panels
# to each. Val(mask) selects which of A, B and C are in shared memory.
@kernel function workgroup_mxu_tiles!(C, first_result, @Const(A), @Const(B), ::Val{Mask}, ::Val{Factor}, ::Val{Resident}, ::Val{K}) where {Mask, Factor, Resident, K}
    a, b, c = @mxumem (eltype(A), eltype(C)) (64, 64, K) factor = Factor
    as = @localmem eltype(A) (Mask & 1 == 0 ? (1, 1) : (64, 64))
    bs = @localmem eltype(B) (Mask & 2 == 0 ? (1, 1) : (64, 64))
    cs = @localmem eltype(C) (Mask & 4 == 0 ? (1, 1) : (64, 64))
    @uniform begin
        _, group = @index(Group, NTuple)
        rows = group == 1 ? (2:65) : (70:75)
        cols = group == 1 ? (3:66) : (71:81)
        cg = view(C, rows, cols)
        ct = Mask & 4 == 0 ? cg : view(cs, 1:length(rows), 1:length(cols))
        lane, width = @index(Local, Linear), mxu_width(c) * mxu_count(c)
        if Mask & 4 != 0
            for e in lane:width:length(cg)
                ct[e] = cg[e]
            end
        end
    end
    @synchronize()
    @uniform Resident && mxu_load!(c, ct)
    for pair in 1:(Resident ? 4 : 2)
        @uniform begin
            # The resident caller selects unrelated A/B origins, an empty pair, then repeats a pair.
            ka = Resident ? (pair == 2 ? (1:0) : pair == 3 ? (1:64) : (65:77)) : (pair == 1 ? (1:64) : (65:83))
            kb = Resident && (pair == 1 || pair == 4) ? (33:45) : ka
            ag, bg = view(A, rows, ka), view(B, kb, cols)
            at = Mask & 1 == 0 ? ag : view(as, 1:length(rows), 1:length(ka))
            bt = Mask & 2 == 0 ? bg : view(bs, 1:length(kb), 1:length(cols))
            if Mask & 1 != 0
                for e in lane:width:length(ag)
                    at[e] = ag[e]
                end
            end
            if Mask & 2 != 0
                for e in lane:width:length(bg)
                    bt[e] = bg[e]
                end
            end
        end
        @synchronize()
        @uniform begin
            # Without a resident accumulator, each pair starts from C and publishes it.
            Resident || mxu_load!(c, ct)
            workgroup_mxu_accumulate!(a, b, c, at, bt)
            # The next pair overwrites shared inputs.
            Resident ? mxu_synchronize(a, b) : mxu_store!(ct, c)
        end
        @uniform if pair == 1
            out = view(Resident ? first_result[1] : first_result, rows, cols)
            for e in mod1(lane + 1, width):width:length(ct)
                out[e] = ct[e]
            end
        end
    end
    @uniform if Resident
        mxu_store!(ct, c)
        out = view(first_result[2], rows, cols)
        for e in mod1(lane + 1, width):width:length(ct)
            out[e] = ct[e]
        end
    end
    @uniform if Mask & 4 != 0
        for e in mod1(lane + 1, width):width:length(cg)
            cg[e] = ct[e]
        end
    end
end

@kernel function workgroup_mxu_seed_store!(C, @Const(seed), @Const(A), @Const(B), ::Val{K}, twice = false, publish = true, reload = false) where {K}
    a, b, c = @mxumem (eltype(A), eltype(C)) (64, 64, K)
    @uniform begin
        mxu_load!(c, seed)
        mxu_load!(a, A)
        mxu_load!(b, B)
        mxu_muladd!(c, a, b)
        publish || return
        if reload  # put C in again without storing the first product
            mxu_load!(c, seed)
            mxu_muladd!(c, a, b)
        end
        mxu_store!(C, c)
        if twice
            mxu_load!(c, C)
            mxu_muladd!(c, a, b)
            mxu_store!(C, c)
        end
    end
end

@kernel function workgroup_mxu_simple!(C, A, B, dims::Val{Dims} = Val((7, 5, 8)), ::Val{Factor} = Val(())) where {Dims, Factor}
    a, b, c = @mxumem (eltype(A), eltype(C)) Dims factor = Factor
    @uniform workgroup_mxu_update!(a, b, c, C, A, B)
end

# The caller loads one declared step of A and B at a time, K deep, and zero-pads the last.
@kernel function workgroup_mxu_steps!(C, @Const(A), @Const(B), ::Val{K}) where {K}
    a, b, c = @mxumem (eltype(A), eltype(C)) (64, 64, K)
    @uniform begin
        mxu_load!(c, C)
        for k in 1:K:size(A, 2)
            ks = k:min(k + K - 1, size(A, 2))
            mxu_load!(a, view(A, :, ks))
            mxu_load!(b, view(B, ks, :))
            mxu_muladd!(c, a, b)
        end
        mxu_store!(C, c)
    end
end

@kernel function workgroup_mxu_order!(
        C, snapshot, A, B, stop = KernelAbstractions.KI.get_local_id().x == 0,
        dims::Val{Dims} = Val((32, 1, 1))
    ) where {Dims}
    a, b, c = @mxumem (Int32, Int32) Dims
    @uniform workgroup_mxu_update!(a, b, c, C, A, B)
    lane = @index(Local, Linear)
    entry = ntuple(_ -> (return C[lane]), Val(1))
    snapshot[lane] = entry[1]
    @uniform begin
        if stop
            return
        end
        workgroup_mxu_update!(a, b, c, C, A, B)
    end
end

@kernel function workgroup_mxu_overload!(out, ::Val{false})
    i = @index(Global, Linear)
    out[i] = 1
end
@kernel function workgroup_mxu_overload!(out, ::Val{true})
    a, b, c = @mxumem (Int32, Int32) (4, 3, 2)
    i = @index(Global, Linear)
    out[i] = mxu_shape(c)[1]
end

@kernel function workgroup_mxu_owners!(out, tmem, ::Val{K}) where {K}
    a, b, c = @mxumem (Float16, Float32) (64, 64, K) factor = (1, 3)
    @uniform if @index(Group, Linear) == 1
        if tmem !== nothing && @index(Local, Linear) == 1
            # Make the native reservation observable even when the workgroup exits without an MMA.
            @inbounds tmem[1] = c.work.storage.control[1]
        end
        return
    end
    i = @index(Global, Linear)
    out[i] = (mxu_width(c), mxu_index(c), mxu_count(c))
end

# C is published before D is checked, and c keeps its value across the store.
@kernel function workgroup_mxu_two!(C, other, @Const(A), @Const(B), ::Val{K}) where {K}
    a, b, c = @mxumem (Float16, Float32) (64, 64, K)
    a2, b2, d = @mxumem (Float16, Float32) (64, 64, K)
    @uniform begin
        mxu_load!(c, C)
        mxu_load!(d, other)
        workgroup_mxu_accumulate!(a, b, c, A, B)
        mxu_store!(C, c)
        workgroup_mxu_accumulate!(a2, b2, d, A, B)
        mxu_store!(other, d)
        workgroup_mxu_accumulate!(a, b, c, A, B)
        mxu_store!(C, c)
    end
end

@kernel function workgroup_mxu_validate!(C, @Const(A), @Const(B), status, ::Val{K}) where {K}
    a, b, c = @mxumem (Float16, Float32) (64, 64, K)
    @uniform workgroup_mxu_update!(a, b, c, C, A, B)
    bad = @groupreduce(|, C[@index(Local, Linear)] < 0, false)
    @uniform if bad
        if @index(Local, Linear) == 1
            status[@index(Group, Linear)] = true
        end
        return
    end
    @uniform workgroup_mxu_update!(a, b, c, C, A, B)
end

@kernel function workgroup_mxu_typed!(C, A, B, ::Val{TA}, ::Val{TC}, ::Val{K}) where {TA, TC, K}
    a, b, c = @mxumem (TA, TC) (33, 19, K) factor = (2, 2)
    @uniform workgroup_mxu_update!(a, b, c, C, A, B)
end

@kernel function workgroup_mxu_layout!(indices, groups)
    a, b, c = @mxumem (Int32, Int32) (4, 3, 2)
    i = @index(Global, Linear)
    indices[i] = i
    @uniform if @index(Local, Linear) == 1
        groups[@index(Group, Linear)] = (prod(@groupsize()), mxu_width(c) * mxu_count(c))
    end
end

@kernel function workgroup_mxu_reduce!(out)
    a, b, c = @mxumem (Int32, Int32) (4, 3, 2)
    i = @index(Global, Linear)
    total = @groupreduce(+, Int32(1), Int32(0))
    out[i] = total
end

# CUDA's baseline sm_100 target uses warp MMA even on a physical B200. The second value names
# the whole-workgroup instruction of an `sm_100a/f` or `sm_90a` target.
function workgroup_mxu_cuda_target(cuda, backend)
    cuda !== nothing && backend isa cuda.CUDABackend || return (false, nothing)
    cc = cuda.CUDACore
    dev = cc.device()
    capability, sm = cc.capability(dev), cc.compiler_config(dev).params.sm
    warp = capability >= v"7.0" && (capability != v"7.5" || cuda.tensor_cores(capability, cc.name(dev)))
    capability == v"10.0" && sm in (cc.SMVersion("100a"), cc.SMVersion("100f")) && return (warp, :tcgen05)
    capability == v"9.0" && sm == cc.SMVersion("90a") && return (warp, :wgmma)
    return (warp, nothing)
end

# The instruction each expectation requires in the device code.
function workgroup_mxu_expect(::Val{:tcgen05}, ptx)
    @test count("tcgen05.alloc.cta_group::1.", ptx) == 1
    @test occursin("tcgen05.mma.cta_group::1.kind::f16", ptx)
    return @test occursin("tcgen05.dealloc.cta_group::1.", ptx)
end
function workgroup_mxu_expect(::Val{:wgmma}, ptx)
    @test occursin("wgmma.mma_async.sync.aligned.m64n", ptx)
    return @test !occursin("mma.sync.aligned.", ptx)
end
workgroup_mxu_expect(::Val{:dpas}, ptx) = @test occursin("OpSubgroupMatrixMultiplyAccumulateINTEL", ptx)
function workgroup_mxu_expect(::Val{:warp}, ptx)
    @test occursin("mma.sync.aligned.", ptx)
    return @test !occursin("tcgen05.alloc", ptx)
end

# The work-items in one unit: B200's whole workgroup, a Hopper warpgroup, or a sub-group.
workgroup_mxu_unit(::Val{:tcgen05}, items, subgroup) = items
workgroup_mxu_unit(::Val{:wgmma}, items, subgroup) = 128
workgroup_mxu_unit(::Val, items, subgroup) = subgroup

# The tile positions of every lane's registers for one side of an instruction.
workgroup_mxu_positions(cfg, side) = [
    layout.position(e) for layout in (KernelAbstractions.mxu_operand(cfg, side, Int32(lane)) for lane in 0:(mxu_width(cfg) - 1))
        for e in 0:(sizeof(layout.registers) ÷ sizeof(layout.type) - 1)
]

# Establish the expected native instructions from the AMD device independently of KA's registration.
function workgroup_mxu_amd_target(amd, backend)
    if amd !== nothing && backend isa amd.AMDGPU.ROCBackend
        roc = amd.AMDGPU
        dev = roc.device()
        arch, wave = roc.HIP.gcn_arch(dev), roc.HIP.wavefrontsize(dev)
        startswith(arch, "gfx11") && wave == 32 && return (r"(?m)^\s*v_wmma_", (Float16, roc.BFloat16))
        if startswith(arch, r"gfx9(0a|4|5)") && wave == 64
            return (r"(?m)^\s*v_mfma_", (Float16, roc.BFloat16, Float32))
        end
    end
    return nothing, ()
end

workgroup_mxu_native(launch) = sprint(io -> (KernelAbstractions.@device_code_native io = io dump_module = true launch()))

# With `stackless`, CUDA code must not use local memory: the areas stay in registers.
function workgroup_mxu_check_mma(launch, expected; stackless = false)
    expected === nothing && return launch()
    ptx = workgroup_mxu_native(launch)
    stackless && expected in (:tcgen05, :wgmma, :warp) && @test !occursin(".local", ptx)
    workgroup_mxu_expect(Val(expected), ptx)
    return nothing
end

function workgroup_mxu_tests(backend, AT)
    b = backend()
    cuda = Base.get_extension(KernelAbstractions, :CUDACoreExt)
    # The whole-workgroup instruction, for FP16 tiles whose shape and group size it accepts.
    cuda_mma, whole = workgroup_mxu_cuda_target(cuda, b)
    sm100 = whole === :tcgen05
    intel = Base.get_extension(KernelAbstractions, :oneAPIExt)
    register = cuda_mma ? :warp : intel !== nothing && b isa intel.oneAPIBackend && !isempty(intel.shapes()) ? :dpas : nothing
    subgroup = KernelAbstractions.KI.supports_subgroups(b) ? KernelAbstractions.KI.sub_group_size(b) : 32
    # Each work-item on PoCL's software path holds its own A and B areas: declare a small K.
    depth(K) = b isa POCLBackend ? min(K, 4) : K
    rng = Random.MersenneTwister(202612)
    a = Float16.(rand(rng, -3:3, 79, 83))
    bmat = Float16.(rand(rng, -4:4, 83, 85))
    seed = Float32.(rand(rng, 1:6, 79, 85))
    expected, first_expected = copy(seed), fill(-77.0f0, size(seed))
    for (rows, cols) in ((2:65, 3:66), (70:75, 71:81))
        initial = view(seed, rows, cols)
        full = Float32.(a[rows, :]) * Float32.(bmat[:, cols])
        first = Float32.(a[rows, 1:64]) * Float32.(bmat[1:64, cols])
        expected[rows, cols] .= initial .+ full
        first_expected[rows, cols] .= initial .+ first
    end
    A, B = AT(a), AT(bmat)
    @testset "A/B/C placement $mask" for mask in 0:7
        C, first = AT(copy(seed)), AT(fill(-77.0f0, size(seed)))
        # An optional native grouping changes the per-owner pieces, never the workgroup tile.
        factor = mask == 3 ? (1, 3) : mask == 5 ? (2, 4) : ()
        workgroup_mxu_check_mma(mask == 0 ? whole : nothing) do
            workgroup_mxu_tiles!(b, (16, 16))(C, first, A, B, Val(mask), Val(factor), Val(false), Val(depth(64)); ndrange = (16, 32))
        end
        synchronize(b)
        @test Array(C) == expected
        @test Array(first) == first_expected
    end

    @testset "caller-owned accumulator" begin
        reference = copy(seed)
        before = fill(-77.0f0, size(seed))
        written = copy(before)
        for (rr, cc) in ((2:65, 3:66), (70:75, 71:81))
            single = Float32.(a[rr, 1:64]) * Float32.(bmat[1:64, cc])
            twice = Float32.(a[rr, 65:77]) * Float32.(bmat[33:45, cc])
            before[rr, cc] .= seed[rr, cc]
            reference[rr, cc] .+= single .+ twice .+ twice
            written[rr, cc] .= reference[rr, cc]
        end
        # The smaller group rounds up to three warps or two 64-lane waves. All physical
        # lanes participate in the copies. The larger group also exercises one whole-workgroup owner.
        for group in ((16, 16), (10, 8)), mask in (group == (16, 16) ? (0:7) : (0:0))
            C = AT(copy(seed))
            snapshots = (AT(fill(-77.0f0, size(seed))), AT(fill(-77.0f0, size(seed))))
            workgroup_mxu_tiles!(b, group)(C, snapshots, A, B, Val(mask), Val((2, 2)), Val(true), Val(depth(64)); ndrange = group .* (1, 2))
            synchronize(b)
            @test Array(snapshots[1]) == before
            @test Array(snapshots[2]) == written
            @test Array(C) == reference
        end
        # Publishing a seed into a distinct destination with empty K preserves signed zero and NaN payloads.
        bits = reshape(UInt32[0x80000000, 0x7fc00015, 0x3f800000, 0xff800000], 2, 2)
        source, dest = AT(reinterpret.(Float32, bits)), AT(fill(5.0f0, 2, 2))
        empty_A, empty_B = AT(zeros(Float16, 2, 0)), AT(zeros(Float16, 0, 2))
        workgroup_mxu_seed_store!(b, (16, 16))(dest, source, empty_A, empty_B, Val(depth(64)); ndrange = (16, 16))
        synchronize(b)
        @test reinterpret.(UInt32, Array(dest)) == bits
        source = AT(fill(3.0f0, 4, 5))
        valid = AT(zeros(Float32, 4, 5))
        a1, b1 = AT(ones(Float16, 4, 1)), AT(ones(Float16, 1, 5))
        kernel = workgroup_mxu_seed_store!(b, (16, 16))
        # Re-seed the same workspace after an odd number of native panel completions.
        kernel(valid, source, a1, b1, Val(depth(64)), true; ndrange = (16, 16))
        synchronize(b)
        @test Array(valid) == fill(5.0f0, 4, 5)
        kernel(valid, source, a1, b1, Val(depth(64)), false, false; ndrange = (16, 16))
        synchronize(b)
        @test Array(valid) == fill(5.0f0, 4, 5)
        # Loading C again after a multiply, without a store, keeps the native panel's phase.
        reloaded = AT(zeros(Float32, 4, 5))
        kernel(reloaded, source, a1, b1, Val(depth(64)), false, true, true; ndrange = (16, 16))
        synchronize(b)
        @test Array(reloaded) == fill(4.0f0, 4, 5)
        for (m, n) in ((0, 5), (4, 0))
            empty_dest = view(valid, 1:m, 1:n)
            empty_seed = view(source, 1:m, 1:n)
            kernel(empty_dest, empty_seed, AT(ones(Float16, m, 1)), AT(ones(Float16, 1, n)), Val(depth(64)); ndrange = (16, 16))
            synchronize(b)
            @test Array(valid) == fill(5.0f0, 4, 5)
        end

        if b isa POCLBackend || sm100
            # A mismatched destination fails after a valid update, while the accumulator is live.
            bad = AT(fill(-9.0f0, 4, 4))
            exception = sm100 ? cuda.CUDACore.KernelException : KernelAbstractions.POCL.KernelException
            @test_throws exception redirect_stdout(devnull) do
                kernel(bad, source, a1, b1, Val(depth(64)); ndrange = (16, 16))
                synchronize(b)
            end
            @test Array(bad) == fill(-9.0f0, 4, 4)
            kernel(valid, source, a1, b1, Val(depth(64)); ndrange = (16, 16))
            synchronize(b)
            @test Array(valid) == fill(4.0f0, 4, 5)
        end
    end

    @testset "workgroup-local owners for $group" for group in ((8, 8), (8, 16), (8, 20), (16, 16))
        items = prod(group)
        native = whole !== nothing && items >= 128
        owners = AT(fill((0, 0, 0), 3items))
        kernel = workgroup_mxu_owners!(b, group)
        ndrange = (group[1], 3group[2])
        if native && sm100
            address = AT([typemax(UInt32)])
            ptx = workgroup_mxu_native(() -> kernel(owners, address, Val(depth(64)); ndrange))
            @test count("tcgen05.alloc.cta_group::1.", ptx) == 1
            @test count("tcgen05.dealloc.cta_group::1.", ptx) == 1
            @test !occursin("tcgen05.mma", ptx)
            @test only(Array(address)) != typemax(UInt32)
        else
            kernel(owners, nothing, Val(depth(64)); ndrange)
        end
        synchronize(b)
        result = Array(owners)
        width = workgroup_mxu_unit(Val(native ? whole : nothing), items, subgroup)
        @test all(==((0, 0, 0)), view(result, 1:items)) # the first workgroup returned early
        # A padded group's last unit also holds padding work-items.
        @test all(i -> result[i] == (width, (i - 1) % items ÷ width + 1, cld(items, width)), (items + 1):3items)
    end

    @testset "independent workspaces" begin
        av, bv = view(A, 2:14, 1:19), view(B, 1:19, 3:13)
        c = seed[2:14, 3:13]
        product = Float32.(a[2:14, 1:19]) * Float32.(bmat[1:19, 3:13])
        C, other = AT(copy(c)), AT(-c)
        workgroup_mxu_check_mma(register) do
            workgroup_mxu_two!(b, (16, 16))(C, other, av, bv, Val(depth(64)); ndrange = (16, 16))
        end
        synchronize(b)
        @test Array(C) == c + 2 * product
        @test Array(other) == -c + product
        if sm100
            # Nine reservations of 64 columns would exceed the 512 columns of TMEM.
            cfg = KernelAbstractions.mxu_workgroup_config(b, (Float16, Float32), (64, 64, 64), (), 256, 9)
            native = KernelAbstractions.mxu_instruction(KernelAbstractions.mxu_instruction(cfg)())()
            @test KernelAbstractions.mxu_instruction(native) === typeof(b)
        end
    end

    @testset "explicit size for the method with a workspace" begin
        out = AT(zeros(Int, 32))
        @test_throws "requires an explicit workgroup size" workgroup_mxu_overload!(b)(out, Val(true); ndrange = 32)
        workgroup_mxu_overload!(b)(out, Val(false); ndrange = 32)
        synchronize(b)
        @test all(==(1), Array(out))
        workgroup_mxu_overload!(b)(out, Val(true); ndrange = 32, workgroupsize = 32)
        synchronize(b)
        @test all(==(4), Array(out))
    end

    @testset "padded physical groups preserve logical indices" begin
        logical, shape = (3, 3), (6, 5)
        indices, groups = AT(zeros(Int, shape)), AT(fill((0, 0), prod(cld.(shape, logical))))
        workgroup_mxu_layout!(b, logical)(indices, groups; ndrange = shape)
        synchronize(b)
        width = KernelAbstractions.KI.supports_subgroups(b) ? KernelAbstractions.KI.sub_group_size(b) : 32
        @test vec(Array(indices)) == 1:prod(shape)
        @test all(==((9, cld(9, width) * width)), Array(groups))
        out = AT(zeros(Int32, 2width))
        workgroup_mxu_reduce!(b, width)(out; ndrange = 2width)
        synchronize(b)
        @test all(==(width), Array(out))
        width > 1 && @test_throws ArgumentError workgroup_mxu_reduce!(b, width + 1)(out; ndrange = 2width)
    end

    @testset "seed C before the first K panel" begin
        left, right = zeros(Float16, 1, 32), zeros(Float16, 32, 1)
        left[1], right[1] = 4096, 4096
        left[end], right[end] = 1, 1
        C = AT(fill(-Float32(2^24), 1, 1))
        workgroup_mxu_simple!(b, (16, 16))(C, AT(left), AT(right), Val((64, 64, depth(64))); ndrange = (16, 16))
        synchronize(b)
        @test only(Array(C)) == 1.0f0
    end

    @testset "one update across the full K dimension" begin
        # A native panel holds the declared K, so on B200 and Hopper each tile declares a K that fits one.
        cases = [(tile, (tile..., whole !== nothing ? k : depth(160)), (16, 16)) for (tile, k) in (((64, 64), 128), ((128, 128), 64))]
        if whole !== nothing
            # Clip one input at a time so the other can still use the aligned copy.
            for group in ((16, 16), (16, 24)), dims in ((128, 256, 32), (127, 256, 32), (128, 255, 32))
                push!(cases, ((128, 256), dims, group))
            end
        end
        for (tile, (m, n, k), group) in cases
            left = Float16.(rand(rng, -2:2, m, k))
            right = Float16.(rand(rng, -2:2, k, n))
            initial = Float32.(rand(rng, -4:4, m, n))
            # This entry distinguishes starting from C from adding C after the product.
            left[1, :] .= 0
            right[:, 1] .= 0
            left[1, 1] = right[1, 1] = 4096
            left[1, end] = right[end, 1] = 1
            initial[1, 1] = -Float32(2^24)
            reference = initial + Float32.(left) * Float32.(right)
            reference[1, 1] = 1
            out, lhs, rhs = AT(initial), AT(left), AT(right)
            workgroup_mxu_check_mma(whole === nothing ? register : whole) do
                workgroup_mxu_simple!(b, group)(out, lhs, rhs, Val((tile..., k)); ndrange = group)
            end
            synchronize(b)
            @test Array(out) == reference
        end
    end

    @testset "declared step of $K for $TA → $TC" for (TA, TC) in ((Float16, Float32), (Int32, Int32)), K in (b isa POCLBackend ? (2, 3, 4) : (16, 24, 32))
        lhs, rhs, seed_ = TA.(rand(rng, -3:3, 61, 83)), TA.(rand(rng, -3:3, 83, 50)), TC.(rand(rng, -3:3, 61, 50))
        C = AT(seed_)
        expected = TA !== Float16 ? nothing : whole !== nothing && iszero(K % 16) ? whole : register
        workgroup_mxu_check_mma(expected; stackless = true) do
            workgroup_mxu_steps!(b, (16, 16))(C, AT(lhs), AT(rhs), Val(K); ndrange = (16, 16))
        end
        synchronize(b)
        @test Array(C) == seed_ + TC.(lhs) * TC.(rhs)
    end

    @testset "ordering and convergent return" begin
        a, bm = AT(fill(Int32(2), 32, 1)), AT(ones(Int32, 1, 1))
        for stop in (false, true)
            C, snapshot = AT(fill(Int32(7), 32, 1)), AT(zeros(Int32, 32))
            args = stop ? (true,) : () # the device-only default is independent of the declaration
            workgroup_mxu_order!(b, 32)(C, snapshot, a, bm, args...; ndrange = 32)
            synchronize(b)
            @test all(==(9), Array(snapshot))
            @test all(==(stop ? 9 : 11), Array(C))
        end
    end

    @testset "workgroup validation and retry" begin
        group = (16, 16)
        seed = ones(Float32, group)
        seed[37] = -2 # Only this work-item sees a negative output after the first update.
        C = AT(copy(seed))
        A, B = AT(ones(Float16, 16, 1)), AT(ones(Float16, 1, 16))
        for (bad, increment) in ((true, 1), (false, 3))
            status = AT([false])
            workgroup_mxu_check_mma(bad ? whole : nothing) do
                workgroup_mxu_validate!(b, group)(C, A, B, status, Val(depth(64)); ndrange = group)
            end
            synchronize(b)
            @test only(Array(status)) == bad
            @test Array(C) == seed .+ increment
        end
    end

    @testset "precision selection" begin
        plan(types, shape = (4, 3, 2)) = KernelAbstractions.mxu_workgroup_config(b, types, shape, (), 32)
        @test_logs (:warn, r"Computing MXU tiles in software") (plan((Int32, Int32)), plan((Int32, Int32), (2, 3, 4)))
        # A deep software area warns about compilation, once.
        deep = KernelAbstractions.MXU_SOFTWARE_MAX_K + 1
        @test_logs (:warn, r"Computing MXU tiles in software") (:warn, r"Declare K ≤") (plan((Int32, Int32), (2, 3, deep)), plan((Int32, Int32), (2, 3, deep)))
        @test_logs (:warn, r"Computing MXU tiles in software") plan((Int32, Int32), (2, 3, deep - 1))
        # A tile that needs more than twice a work-item's registers warns.
        if KernelAbstractions.mxu_registers(b) !== nothing
            @test_logs (:warn, r"more than twice") match_mode = :any plan((Int32, Int32), (256, 256, 4))
        end
        @test_throws ArgumentError plan((String, Float32))
        @test_throws ArgumentError plan((Int32, Bool))
        @test_throws ArgumentError plan((Float32, Complex{Bool}))
        @test_throws ArgumentError plan((ComplexF32, Float32))
        @test KernelAbstractions.mxu_supports_software(b, Bool, Int32)
        @test KernelAbstractions.mxu_supports_software(b, Float32, ComplexF32)
        @test_throws ArgumentError plan((Int32, Int32), (1, 0, 1))
        @test_throws ArgumentError plan((Int32, Int32), (3, 2))
    end

    @testset "lane layouts cover $TA → $TC tiles of $shape" for (TA, TC) in (
                (Float16, Float32), (Float16, Float16), (Float32, Float32), (Float64, Float64), (Int8, Int32), (UInt8, Int32),
            ), shape in KernelAbstractions.mxu_shapes(b, TA, TC)
        M, N, K = shape
        cfg = KernelAbstractions.MXUConfig{M, N, K, TA, TC, subgroup, typeof(b)}()
        a, b_, c = map(side -> workgroup_mxu_positions(cfg, side), (Val(:a), Val(:b), Val(:c)))
        tile(rows, cols) = Set((i, j) for i in 0:(rows - 1), j in 0:(cols - 1))
        @test Set(a) == tile(M, K)
        @test Set(b_) == tile(K, N)
        # exactly one lane stores each element of C
        @test Set(c) == tile(M, N) && length(c) == M * N
    end
    # wgmma reads A and B from shared memory and keeps C in a warpgroup's registers. The host
    # checks C's layout for every N without a Hopper GPU.
    @testset "wgmma C layout covers 64×$N" for N in (cuda === nothing ? () : cuda.SM90_COLUMNS)
        c = workgroup_mxu_positions(cuda.WGMMA{N, Float16, Float32}(), Val(:c))
        @test Set(c) == Set((i, j) for i in 0:63, j in 0:(N - 1)) && length(c) == 64N
    end
    # A piece whose accumulators don't fit the registers of a large workgroup uses mma.sync:
    # on an H100 ptxas rejected 256×256 tiles with 4 and 8 warpgroups. The device gives the registers.
    @testset "wgmma pieces of $shape with $items work-items" for (shape, items, columns) in (
            cuda !== nothing && b isa cuda.CUDABackend ? (
                    ((64, 64, 128), 256, 32), ((128, 256, 64), 256, 256), ((128, 256, 64), 384, 256),
                    ((128, 256, 16), 512, 128), ((128, 256, 16), 1024, 64), ((256, 256, 16), 512, nothing),
                    ((256, 256, 32), 1024, nothing),
                ) : ()
        )
        @test cuda.sm90_mma(b, shape..., items) == (columns === nothing ? nothing : cuda.SM90MMA{shape[3], columns})
    end

    @testset "input and accumulator precisions" begin
        x = 1.0f0 + 2.0f0^(-16)
        C = AT(zeros(Float32, 1, 1))
        workgroup_mxu_simple!(b, 32)(C, AT(fill(x, 1, 1)), AT(ones(Float32, 1, 1)); ndrange = 32)
        synchronize(b)
        @test only(Array(C)) == x

        left = ComplexF32[1 + 2im 3 - im]
        right = reshape(ComplexF32[2 - im, -1 + 3im], 2, 1)
        C = AT(fill(ComplexF32(5, -2), 1, 1))
        workgroup_mxu_simple!(b, 32)(C, AT(left), AT(right); ndrange = 32)
        synchronize(b)
        @test only(Array(C)) == ComplexF32(9, 11)

        types = [(Float16, Float16), (Float16, Float32), (Float32, Float32), (Int8, Int32), (UInt8, Int32)]
        KernelAbstractions.supports_float64(b) && push!(types, (Float64, Float64))
        amd = Base.get_extension(KernelAbstractions, :AMDGPUExt)
        cuda !== nothing && b isa cuda.CUDABackend && push!(types, (cuda.BFloat16, Float32))
        amd !== nothing && b isa amd.AMDGPU.ROCBackend && push!(types, (amd.AMDGPU.BFloat16, Float32))
        amd_opcode, amd_inputs = workgroup_mxu_amd_target(amd, b)
        # The source matrices use Int32 storage. Each fragment converts to the declared
        # input and accumulator precisions, even at the edges of a composed native piece.
        left = rand(rng, Int32(0):Int32(3), 31, 33)
        right = rand(rng, Int32(0):Int32(3), 33, 17)
        expected = left * right .+ 4
        A, B = AT(left), AT(right)
        for (TA, TC) in types
            C = AT(fill(4.0f0, size(expected)))
            launch = () -> workgroup_mxu_typed!(b, 128)(C, A, B, Val(TA), Val(TC), Val(depth(35)); ndrange = 128)
            if TC === Float32 && TA in amd_inputs
                @test occursin(amd_opcode, workgroup_mxu_native(launch))
            else
                launch()
            end
            synchronize(b)
            @test Array(C) == expected

            for shape in KernelAbstractions.mxu_shapes(b, TA, TC)
                m, n, k = shape
                cfg = KernelAbstractions.mxu_workgroup_config(b, (TA, TC), shape, (), 128)
                @test mxu_shape(KernelAbstractions.mxu_instruction(cfg)()) == shape
                # On modern CUDA this also selects the narrower K of earlier instruction
                # generations. A different seed at each coordinate checks the register layout.
                domain = TA <: Unsigned ? (0:3) : (-3:3)
                a, bm = TA.(rand(rng, domain, m, k)), TA.(rand(rng, domain, k, n))
                a[1, :] .= 3
                bm[:, 1] .= 3
                seed = TC === Int32 ? [typemax(Int32) - Int32(mod(i + j, 4)) for i in 1:m, j in 1:n] :
                    TC[mod(i + 2j, 7) for i in 1:m, j in 1:n]
                reference = seed .+ TC.(a) * TC.(bm)
                C = AT(seed)
                workgroup_mxu_simple!(b, 128)(C, AT(a), AT(bm), Val(shape); ndrange = 128)
                synchronize(b)
                @test Array(C) == reference
                TC === Int32 && @test reference[1, 1] < 0
            end
        end
    end

    @testset "poisoned input margins and launch-time group size" begin
        # Identity ranges preserve the parent indices on that axis. Stepped ranges
        # put NaNs between valid inputs and sentinels between valid output rows.
        left, right = fill(Float16(NaN), 10, 15), fill(Float16(NaN), 11, 10)
        left[2:7, 2:2:14] .= -2
        right[3:9, 2:2:10] .= 3
        av = view(AT(left), Base.IdentityUnitRange(2:7), 2:2:14)
        bv = view(AT(right), Base.IdentityUnitRange(3:9), 2:2:10)
        reference = fill(-77.0f0, 13, 9)
        reference[2:2:12, 3:7] .= 1
        C = AT(copy(reference))
        cv = view(C, 2:2:12, Base.IdentityUnitRange(3:7))
        @test (firstindex(av, 1), firstindex(bv, 1), firstindex(cv, 2)) == (2, 3, 3)
        for group in ((8, 8), (8, 16), (16, 16))
            expected = whole !== nothing && prod(group) >= 128 ? whole : register
            workgroup_mxu_check_mma(expected) do
                workgroup_mxu_simple!(b)(cv, av, bv, Val((64, 64, depth(64))); ndrange = group, workgroupsize = group)
            end
            synchronize(b)
            reference[2:2:12, 3:7] .-= 42
            @test Array(C) == reference
        end
        workgroup_mxu_typed!(b, 128)(cv, av, bv, Val(Float16), Val(Float32), Val(depth(35)); ndrange = 128)
        synchronize(b)
        reference[2:2:12, 3:7] .-= 42
        @test Array(C) == reference

        # Aligned contiguous views read whole blocks where every K step lies inside them.
        # A declared K below the instruction's and a partial last step still read zeros.
        # B also starts at an odd row offset or has an odd leading dimension.
        for (K, k) in ((32, 32), (8, 8), (32, 24)), (row, ld) in ((3, 40), (4, 40), (3, 41))
            left, right = fill(Float16(NaN), 72, 40), fill(Float16(NaN), ld, 72)
            a, bm = Float16.(rand(rng, -3:3, 64, k)), Float16.(rand(rng, -3:3, k, 64))
            left[5:68, 3:(k + 2)], right[row:(row + k - 1), 5:68] = a, bm
            seed = Float32.(rand(rng, 1:6, 64, 64))
            C = AT(seed)
            av, bv = view(AT(left), 5:68, 3:(k + 2)), view(AT(right), row:(row + k - 1), 5:68)
            workgroup_mxu_simple!(b, 128)(C, av, bv, Val((64, 64, depth(K))), Val((2, 2)); ndrange = 128)
            synchronize(b)
            @test Array(C) == seed .+ Float32.(a) * Float32.(bm)
        end
    end

    @testset "declared dimensions" begin
        dims = (7, 5, 8)
        c, a, bm = ones(Float32, 6, 3), ones(Float32, 6, 8), ones(Float32, 8, 3)
        cfg = KernelAbstractions.mxu_workgroup_config(b, (Float32, Float32), dims, (), 32)
        work = KernelAbstractions.MXUWorkspace(cfg, nothing)
        # Host vectors stand in for the private storage of a kernel.
        area(side, size) = KernelAbstractions.MXUArea{side}(work, [], collect(size))
        @test mxu_shape(area(:c, (0, 0))) == dims
        @test_throws DimensionMismatch mxu_load!(area(:c, (0, 0)), ones(8, 3))
        @test_throws DimensionMismatch mxu_load!(area(:a, (0, 0)), ones(6, 10))
        @test_throws DimensionMismatch mxu_load!(area(:b, (0, 0)), ones(8, 6))
        @test_throws DimensionMismatch mxu_muladd!(area(:c, size(c)), area(:a, size(a)), area(:b, (7, 3)))
        @test_throws DimensionMismatch mxu_muladd!(area(:c, (6, 2)), area(:a, size(a)), area(:b, size(bm)))
        @test_throws DimensionMismatch mxu_store!(view(c, :, 1:2), area(:c, size(c)))
        C = AT(c)
        workgroup_mxu_simple!(b, 32)(C, AT(a), AT(bm); ndrange = 32)
        synchronize(b)
        @test Array(C) == fill(9.0f0, size(c))
        workgroup_mxu_simple!(b, (16, 16))(C, AT(zeros(Float16, 6, 0)), AT(zeros(Float16, 0, 3)), Val((64, 64, depth(64))); ndrange = (16, 16))
        synchronize(b)
        @test Array(C) == fill(9.0f0, size(c))
        if b isa POCLBackend
            @test_throws KernelAbstractions.POCL.KernelException redirect_stdout(devnull) do
                workgroup_mxu_simple!(b, 32)(C, AT(a), AT(ones(Float32, 7, 3)), Val(dims); ndrange = 32)
                synchronize(b)
            end
            @test Array(C) == fill(9.0f0, size(c))
        elseif sm100
            group = (16, 16)
            single = workgroup_mxu_simple!(b, group)
            A, B = AT(Float16.(a)), AT(Float16.(bm))
            bad_B = AT(ones(Float16, 7, 3))
            C, D = AT(c), AT(fill(-3.0f0, 6, 2))
            @test_throws cuda.CUDACore.KernelException begin
                single(C, A, bad_B, Val((64, 64, depth(64))); ndrange = group)
                synchronize(b)
            end
            @test Array(C) == c
            # Two declarations use registers. The first update succeeds before D fails its size check.
            @test_throws cuda.CUDACore.KernelException begin
                workgroup_mxu_two!(b, group)(C, D, A, B, Val(64); ndrange = group)
                synchronize(b)
            end
            @test Array(C) == c .+ 8 && all(==(-3.0f0), Array(D))
            single(C, A, B, Val((64, 64, depth(64))); ndrange = group)
            synchronize(b)
            @test Array(C) == c .+ 16
        end
    end

    @testset "collective declarations" begin
        @test_throws "declared with `@mxumem`" macroexpand(
            @__MODULE__, :(
                @kernel function missing!(c, a, b)
                    @uniform mxu_muladd!(c, a, b)
                end
            )
        )
        @test_throws "top-level `@uniform`" macroexpand(
            @__MODULE__, :(
                @kernel function nonuniform!(C, A, B)
                    a, b, c = @mxumem (Float16, Float32) (4, 3, 2)
                    mxu_muladd!(c, a, b)
                end
            )
        )
        @test_throws "bounds-checked" macroexpand(
            @__MODULE__, :(
                @kernel unsafe_indices = true function unchecked!(C, A, B)
                    a, b, c = @mxumem (Float16, Float32) (4, 3, 2)
                    @uniform workgroup_mxu_update!(a, b, c, C, A, B)
                end
            )
        )
        @test_throws "a, b, c = @mxumem" macroexpand(
            @__MODULE__, :(
                @kernel function one_name!(C, A, B)
                    work = @mxumem (Float16, Float32) (4, 3, 2)
                    @uniform mxu_load!(work, C)
                end
            )
        )
    end

    # NVIDIA's devices of compute capability 7.5 with tensor cores are told by their name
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
    return nothing
end
