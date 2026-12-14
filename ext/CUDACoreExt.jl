module CUDACoreExt

# CUDA implements the same workgroup tile update with warp register fragments or an
# SM100 workspace shared by all work-items.

import KernelAbstractions as KA
import KernelAbstractions: MXUConfig, MXURegisterLayout, mxu_shapes, mxu_operand, mxu_load_operand, mxu_load_c, mxu_muladd,
    mxu_store!, mxu_software_type, mxu_accumulator_position, mxu_load_values, mxu_store_c_values!
import KernelInterface as KI
import CUDACore
using LLVM.Interop: @typed_ccall
using CUDACore: @asmcall, CUDABackend, BFloat16, AS, CuDeviceArray, CuDeviceMatrix, CG

mxu_software_type(::CUDABackend, ::Type{BFloat16}) = true

# KA launches MXU workgroups linearly. Both paths number warps and their lanes from zero.
@inline warp_indices() = divrem(KI.get_local_id(Int32).x - 1, 32)

## mma.sync warp register fragments

# A warp owns one output fragment. Its lanes load and store their assigned matrix elements.
const MXU{M, K, TA, TC} = MXUConfig{M, 8, K, TA, TC, 32, CUDABackend}

# The 0-based (row, column) of element `e` of the calling thread in a block of `A` with `M`
# rows; a thread holds `p` consecutive elements of a row. `B`: the same for 8 rows,
# transposed. `C`: the same with `p = 2`.
@inline function warp_position(e, p, M)
    _, lane = warp_indices()
    # For four m8n8k4 tiles, bits 2–3 of the lane select the tile and bits 0–1 and 4 its row.
    M == 32 && return lane % 4 + lane ÷ 16 * 4 + lane ÷ 4 % 4 * 8, e
    return lane ÷ 4 + 8 * (e ÷ p % (M ÷ 8)), p * (lane % 4) + e % p + 4p * (e ÷ (p * M ÷ 8))
end

# CUDA's half-precision vector register holds two adjacent scalar half-words.
const Vec2 = NTuple{2, VecElement{Float16}}

# B uses the instruction's transposed coordinates and eight output columns.
@inline function warp_b_position(e, per, rows)
    row, k = warp_position(e, per, rows)
    return k, row % 8
end

# The same coordinates seed C and store its result through KA's bounded fragment operations.
@inline function mxu_accumulator_position(::MXU{M, K, TA, TC}, e) where {M, K, TA, TC}
    row, col = warp_position(e, 2, M)
    # Volta exchanges bit 1 of the row and column of Float32 accumulators.
    swap = M == 32 && TC === Float32 ? (row ⊻ col) & 2 : 0
    return row ⊻ swap, col ⊻ swap
end

## mma.sync selection and warp operations

# At launch, use the device name to distinguish models sharing compute capability 7.5.
tensor_cores(capability, name) = capability != v"7.5" || occursin(r"RTX|\bT4\b", name)

# NVVM takes individual A, B and C registers and returns its C registers in a struct.
@inline @generated function warp_mma(::Val{Name}, ::Type{C}, registers...) where {Name, C}
    result = NamedTuple{ntuple(i -> Symbol(:d, i), fieldcount(C)), C}
    args = [:(registers[$i]) for i in eachindex(registers)]
    return :(Tuple(ccall($(String(Name)), llvmcall, $result, ($(registers...),), $(args...))))
end

# Each row specifies the matrix and register types, LLVM instruction suffix and supported
# shapes with their minimum capability. Integer accumulators wrap and Float32 inputs retain
# full precision through the fallback. The (32, 8, 4) entry groups four products sharing B.
const HALF = ((16, 8, 16) => v"8.0", (16, 8, 8) => v"7.5", (32, 8, 4) => v"7.0")
const BYTES = ((16, 8, 32) => v"8.0", (16, 8, 16) => v"8.0", (8, 8, 16) => v"7.5")
for (TA, TC, name, RA, RC, shapes) in (
        (Float16, Float32, "f32.f32", Vec2, Float32, HALF),
        (Float16, Float16, "f16.f16", Vec2, Vec2, HALF),
        (BFloat16, Float32, "bf16", Int32, Float32, ((16, 8, 16) => v"8.0", (16, 8, 8) => v"8.0")),
        (Float64, Float64, "f64", Float64, Float64, ((8, 8, 4) => v"8.0",)),
        (Int8, Int32, "s8", Int32, Int32, BYTES),
        (UInt8, Int32, "u8", Int32, Int32, BYTES),
    )
    @eval mxu_shapes(::CUDABackend, ::Type{$TA}, ::Type{$TC}) = let dev = CUDACore.device(), capability = CUDACore.capability(dev)
        tensor_cores(capability, capability == v"7.5" ? CUDACore.name(dev) : "") ?
            Tuple(shape for (shape, needed) in $shapes if capability >= needed) : ()
    end
    # Derive the number of registers each lane contributes to an instruction.
    pa, pc = sizeof(RA) ÷ sizeof(TA), sizeof(RC) ÷ sizeof(TC)
    for ((M, N, K), _) in shapes
        m = M == 32 ? 8 : M   # the rows of the instruction, of which a warp computes `M ÷ m`
        na, nb, nc = M * K ÷ 32pa, K * (M ÷ m) ÷ 4pa, M ÷ 4pc
        cfg = MXU{M, K, TA, TC}
        multiply = Val(Symbol("llvm.nvvm.mma.m$(m)n$(N)k$K.row.col.$name"))
        @eval begin
            @inline KA.mxu_accumulator_type(::$cfg) = NTuple{$nc, $RC}
            @inline mxu_operand(::$cfg, ::Val{:a}) = MXURegisterLayout(
                $TA, NTuple{$na, $RA}, e -> warp_position(e, $pa, $M)
            )
            @inline mxu_operand(::$cfg, ::Val{:b}) = MXURegisterLayout(
                $TA, NTuple{$nb, $RA}, e -> warp_b_position(e, $pa, $(8M ÷ m))
            )
            @inline mxu_muladd(::$cfg, a, b, c) = warp_mma($multiply, typeof(c), a..., b..., c...)
        end
    end
end

## SM100 tcgen05 whole-workgroup operations

# A native schedule reserves N TMEM columns for C and stages Depth consecutive
# K terms for all Threads in the physical workgroup. The caller owns the tile.
struct SM100MMA{Depth, Threads} end
const SM100Config{M, N, K, TA, TC, D, T} = MXUConfig{M, N, K, TA, TC, 32, SM100MMA{D, T}}
const SM100Workspace{M, N, K, TA, TC} = KA.MXUWorkspace{<:SM100Config{M, N, K, TA, TC}}
@inline KA.mxu_width(::SM100Workspace) = KI.get_local_size().x
@inline KA.mxu_index(::SM100Workspace) = 1
@inline KA.mxu_count(::SM100Workspace) = 1
@inline geometry(::SM100Config{M, N, K, TA, TC, D, T}) where {M, N, K, TA, TC, D, T} = (M, N, D, T)
@inline shared_address(array) = UInt(pointer(array)) % UInt32

# The 64³ specialization leaves room for the caller's own shared operands.
KA.mxu_instruction(::CUDABackend, ::Type{<:MXUConfig{64, 64, 64}}, ::Val{T}, ::Type{SM100MMA}) where {T} =
    SM100MMA{16, 32 * cld(T, 32)}
KA.mxu_instruction(b::CUDABackend, tile::Type{<:MXUConfig{64, 64}}, ::Val{T}, ::Type{SM100MMA}) where {T} =
    T == 256 ? SM100MMA{128, 256} : KA.mxu_register_instruction(b, tile)
for (columns, threads) in ((128, 256), (256, 256), (256, 384))
    @eval KA.mxu_instruction(::CUDABackend, ::Type{<:MXUConfig{128, $columns}}, ::Val{$threads}, ::Type{SM100MMA}) =
        SM100MMA{32, $threads}
end

function supports_tcgen05()
    dev = CUDACore.device()
    return CUDACore.capability(dev) == v"10.0" &&
        CUDACore.compiler_config(dev).params.sm in (CUDACore.SMVersion("100a"), CUDACore.SMVersion("100f"))
end

# One work-item issues the instruction for the entire workgroup's accumulator.
@inline tcgen05_f16(base, a, b, descriptor) = @asmcall(
    "{ .reg .pred p; setp.eq.u32 p, 0, 0; tcgen05.mma.cta_group::1.kind::f16 [\$0],
         \$1, \$2, \$3, {\$4,\$4,\$4,\$4}, p; }",
    "r,l,l,r,r,~{memory}", true, Cvoid, Tuple{UInt32, UInt64, UInt64, UInt32, UInt32},
    base, a, b, descriptor, UInt32(0)
)

# Each validated precision selects a multiply, its K step and A/B and C formats.
for (TA, TC, multiply, kstep, abformat, cformat) in (
        (Float16, Float32, tcgen05_f16, 16, 0, 1),
    )
    formats = (cformat << 4) | (abformat << 7) | (abformat << 10) | (1 << 15) # MN-major A
    @eval begin
        function KA.mxu_instruction(b::CUDABackend, tile::Type{<:MXUConfig{M, N, K, $TA, $TC}}, items::Val{T}, declarations::Integer) where {M, N, K, T}
            if declarations == 1 && T >= 128 && supports_tcgen05()
                return KA.mxu_instruction(b, tile, items, SM100MMA)
            end
            return KA.mxu_register_instruction(b, tile)
        end
        @inline function issue_mma!(::SM100Config{M, N, K, $TA, $TC, D}, base, a, b) where {M, N, K, D}
            descriptor = UInt32($formats | ((N ÷ 8) << 17) | ((M ÷ 16) << 24))
            for k in 0:$kstep:(D - 1)
                $multiply(base, a + UInt64(k), b + UInt64(k * sizeof($TA) ÷ 16 * N), descriptor)
            end
            return
        end
    end
end

# Shared words are arranged by element within a vector, source column, and source row vector.
# Reshaping a permuted device array here currently emits a host-runtime call.
struct SM100Panel{Rows, Cols, Threads, T} <: AbstractMatrix{T}
    data::CuDeviceArray{T, 3, AS.Shared}
    descriptor::UInt64
end
Base.size(::SM100Panel{Rows, Cols}) where {Rows, Cols} = (Rows, Cols)
@inline function panel_index(panel::SM100Panel, i, j)
    vector, word = divrem(i - 1, 16 ÷ sizeof(eltype(panel)))
    return word + 1, j, vector + 1
end
Base.@propagate_inbounds Base.getindex(panel::SM100Panel, i::Int, j::Int) = panel.data[panel_index(panel, i, j)...]
Base.@propagate_inbounds function Base.setindex!(panel::SM100Panel, value, i::Int, j::Int)
    panel.data[panel_index(panel, i, j)...] = value
    return panel
end
@inline function SM100Panel{Rows, Cols, Threads}(backing, ::Type{T}, leading, outer) where {Rows, Cols, Threads, T}
    width = 16 ÷ sizeof(T)
    ptr = reinterpret(Core.LLVMPtr{T, AS.Shared}, pointer(backing))
    data = CuDeviceArray{T, 3, AS.Shared}(ptr, (width, Cols, Rows ÷ width))
    descriptor = UInt64(shared_address(backing) >> 4) | (UInt64(leading) << 16) | (UInt64(outer) << 32) | (UInt64(1) << 46)
    return SM100Panel{Rows, Cols, Threads, T}(data, descriptor)
end

# @mxumem declares the workgroup's aligned A/B panels and completion state in shared memory.
# The first warp reserves C in TMEM. At exit KA invalidates the barrier and releases those columns.
@inline function KA.mxu_storage(cfg::SM100Config{M, N, K, TA}) where {M, N, K, TA}
    _, _, depth, threads = geometry(cfg)
    control = KI.localmemory(UInt32, Val((2,)))  # TMEM base and barrier phase
    barrier = KI.localmemory(UInt64, Val((1,)))
    a = SM100Panel{M, depth, threads}(KI.localmemory(UInt128, Val(M * depth * sizeof(TA) ÷ 16)), TA, 8, depth)
    b = SM100Panel{depth, N, threads}(KI.localmemory(UInt128, Val(N * depth * sizeof(TA) ÷ 16)), TA, N, 8)
    thread = KI.get_local_id().x
    if thread <= 32
        @asmcall(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [\$0], \$1;
                     tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;",
            "r,r,~{memory}", true, Cvoid, Tuple{UInt32, UInt32}, shared_address(control), UInt32(N)
        )
    end
    if thread == 1
        @inbounds control[2] = 0
        @asmcall("mbarrier.init.shared::cta.b64 [\$0], 1;", "r,~{memory}", true, Cvoid, Tuple{UInt32}, shared_address(barrier))
    end
    KI.barrier()
    return (; control, barrier, a, b)
end
@inline function KA.mxu_release(work::SM100Workspace{M, N}) where {M, N}
    KI.barrier()
    thread = KI.get_local_id().x
    if thread == 1
        @asmcall("mbarrier.inval.shared::cta.b64 [\$0];", "r,~{memory}", true, Cvoid, Tuple{UInt32}, shared_address(work.storage.barrier))
    end
    if thread <= 32
        base = @inbounds work.storage.control[1]
        @asmcall(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 \$0, \$1;", "r,r,~{memory}",
            true, Cvoid, Tuple{UInt32, UInt32}, base, UInt32(N)
        )
    end
    return nothing
end

# Both TMEM transfer shapes move one vector of sixteen 32-bit words per lane.
const TMEMWords = NTuple{16, VecElement{UInt32}}
const TMEMPointer = Core.LLVMPtr{UInt32, 6}
const SharedBarrier = Core.LLVMPtr{UInt64, AS.Shared}
for (rows, form) in ((64, "16x128b.x8"), (128, "32x32b.x16"))
    load, store = "llvm.nvvm.tcgen05.ld.$form", "llvm.nvvm.tcgen05.st.$form"
    @eval @inline function tmem_load(address, ::SM100Config{$rows})
        words = @typed_ccall($load, llvmcall, TMEMWords, (TMEMPointer, Bool), address, Val(false))
        @asmcall("tcgen05.wait::ld.sync.aligned;", "~{memory}", true)
        return words
    end
    @eval @inline tmem_store(address, words, ::SM100Config{$rows}) =
        @typed_ccall($store, llvmcall, Cvoid, (TMEMPointer, TMEMWords, Bool), address, words, Val(false))
end

# Sets of four warps cover the four TMEM row bands and split the columns.
# At 64 rows, four lanes share a row and alternate words are eight
# rows apart. At 128 rows, each lane owns one row and consecutive columns.
@inline tmem_position(::SM100Config{64}, band, lane, col, q) =
    (16band + lane ÷ 4 + 1 + 8 * (q % 2), col + lane % 4 + 4 * (q ÷ 2))
@inline tmem_position(::SM100Config{128}, band, lane, col, q) = (32band + lane + 1, col + q)
# Four participating warps cover 128 lanes × 16 words per transaction.
@inline function c_chunks(cfg::SM100Config{M, N}, base) where {M, N}
    warp, lane = warp_indices()
    unit, band = divrem(warp, 4)
    units, span = last(geometry(cfg)) ÷ 128, 128 * 16 ÷ M
    columns = (unit * span + 1):(units * span):N
    address(col) = reinterpret(TMEMPointer, UInt(base + (UInt32(band) << 21) + UInt32(col - 1)))
    chunks = ((address(col), q -> tmem_position(cfg, band, lane, col, q)) for col in columns)
    return unit < units, chunks
end
@inline function full_c(C, ::SM100Config{M, N, K, TA, TC}) where {M, N, K, TA, TC}
    full = size(C) == (M, N) && eltype(C) === TC && firstindex(C, 1) == firstindex(C, 2) == 1
    return full ? Val(true) : Val(false)
end

# A dense global matrix gives the address and byte stride; unit-range views reindex into it.
@inline global_source(X, i, j) = nothing
@inline global_source(X::CUDACore.Const, i, j) = global_source(X.a, i, j)
@inline function global_source(X::CuDeviceMatrix{T, AS.Global}, i, j) where {T}
    src = @inbounds pointer(X, LinearIndices(X)[i, j])
    return reinterpret(Core.LLVMPtr{UInt128, AS.Global}, src), UInt(stride(X, 2)) * sizeof(T)
end
@inline function global_source(X::SubArray{T, 2, P, <:Tuple{AbstractUnitRange, AbstractUnitRange}}, i, j) where {T, P}
    rows, cols = parentindices(X)
    return @inbounds global_source(parent(X), rows[i], cols[j])
end
@inline function vector_source(dest, X, i, j)
    eltype(X) === eltype(dest) && firstindex(X, 1) == firstindex(X, 2) == 1 || return nothing
    i - 1 + size(dest, 1) <= size(X, 1) && j - 1 + size(dest, 2) <= size(X, 2) || return nothing
    source = global_source(X, i, j)
    isnothing(source) && return nothing
    src, ld = source
    return iszero((UInt(src) | ld) & 15) ? source : nothing  # align the first vector and each column
end

# Each work-item copies its 16-byte vectors. A and B choose their sources independently.
@inline function mxu_load_operand(panel::SM100Panel{Rows, Cols, Threads}, X, i, j) where {Rows, Cols, Threads}
    source = vector_source(panel, X, i, j)
    if isnothing(source)
        KA.mxu_copy_operand!(panel, X, i, j, Threads)
        return panel
    end
    src, ld = source
    base = reinterpret(Core.LLVMPtr{UInt128, AS.Shared}, pointer(panel.data))
    width = 16 ÷ sizeof(eltype(panel))
    count = Rows * Cols ÷ width
    tid = KI.get_local_id(Int32).x - 1
    for start in 0:Threads:(count - 1)
        q = UInt32(tid) + UInt32(start)
        if start + Threads <= count || q < UInt32(count)
            col, rv = divrem(q, UInt32(Rows ÷ width))
            dst = base + ((rv * UInt32(Cols) + col) << 4)
            CG.pipeline_memcpy_async(dst, src + (UInt(rv) << 4) + UInt(col) * ld)
        end
    end
    return panel
end

# This whole-workgroup owner performs each phase of KA's common output loop.
# Every work-item loads the same operand pair and observes each panel barrier.
@inline KA.mxu_operation(work::SM100Workspace) = (work, Base.front(geometry(work.cfg)))
@inline function mxu_load_c(work::SM100Workspace{M, N, K, TA, TC}, C, i, j) where {M, N, K, TA, TC}
    base, phase = @inbounds work.storage.control[1], work.storage.control[2]
    full = full_c(C, work.cfg)
    active, chunks = c_chunks(work.cfg, base)
    if active  # surplus warps still stage operands and participate in workgroup barriers
        for (address, position) in chunks
            values = mxu_load_values(position, TC, C, Val(16), full)
            tmem_store(address, reinterpret(TMEMWords, values), work.cfg)
        end
        @asmcall("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;", "~{memory}", true)
    end
    return (; base, phase)
end
@inline mxu_operand(work::SM100Workspace, ::Val{:a}) = work.storage.a
@inline mxu_operand(work::SM100Workspace, ::Val{:b}) = work.storage.b
@inline function mxu_muladd(work::SM100Workspace, a::SM100Panel, b::SM100Panel, c::NamedTuple)
    CG.pipeline_commit()
    CG.pipeline_wait_prior(Val(0))
    @asmcall("fence.proxy.async.shared::cta;", "~{memory}", true)
    KI.barrier()
    if KI.get_local_id().x == 1
        barrier = pointer(work.storage.barrier)
        @asmcall("tcgen05.fence::after_thread_sync;", "~{memory}", true)
        issue_mma!(work.cfg, c.base, a.descriptor, b.descriptor)
        @typed_ccall("llvm.nvvm.tcgen05.commit.shared.cg1", llvmcall, Cvoid, (SharedBarrier,), barrier)
        while !@typed_ccall(
                "llvm.nvvm.mbarrier.try.wait.parity.scope.cta.space.cta", llvmcall, Bool,
                (SharedBarrier, UInt32), barrier, c.phase
            )
        end
    end
    KI.barrier()  # the shared panels are available for their next load
    return (; c.base, phase = c.phase ⊻ UInt32(1))
end
@inline function mxu_store!(work::SM100Workspace{M, N, K, TA, TC}, C, i, j, acc::NamedTuple) where {M, N, K, TA, TC}
    if KI.get_local_id().x == 1
        @inbounds work.storage.control[2] = acc.phase
    end
    active, chunks = c_chunks(work.cfg, acc.base)
    active || return nothing
    full = full_c(C, work.cfg)
    @asmcall("tcgen05.fence::after_thread_sync;", "~{memory}", true)
    for (address, position) in chunks
        values = reinterpret(NTuple{16, TC}, tmem_load(address, work.cfg))
        mxu_store_c_values!(position, C, values, full)
    end
    @asmcall("tcgen05.fence::before_thread_sync;", "~{memory}", true)
    return nothing
end

end
