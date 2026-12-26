module CUDACoreExt

# CUDA implements the same workgroup tile update with warp register fragments or an
# SM100 workspace shared by all work-items.

import KernelAbstractions as KA
import KernelAbstractions: MXUConfig, MXURegisterLayout, MXUColumn, MXUVec, mxu_shapes, mxu_operand, mxu_load_operand, mxu_load_c, mxu_muladd,
    mxu_store!, mxu_software_type, mxu_load_values, mxu_store_c_values!
import KernelInterface as KI
import CUDACore
using LLVM.Interop: @typed_ccall
using CUDACore: @asmcall, CUDABackend, BFloat16, AS, CuDeviceArray, CuDeviceMatrix, CG

mxu_software_type(::CUDABackend, ::Type{BFloat16}) = true
KA.mxu_registers(::CUDABackend) = 255

## mma.sync warp register fragments

# A warp owns one output fragment. Its lanes load and store their assigned matrix elements.
const MXU{M, K, TA, TC} = MXUConfig{M, 8, K, TA, TC, 32, CUDABackend}

# The 0-based (row, column) of element `e` of a lane in a block of `A` with `M`
# rows; a lane holds `p` consecutive elements of a row. `B`: the same for 8 rows,
# transposed. `C`: the same with `p = 2`.
@inline function warp_position(lane, e, p, M)
    # For four m8n8k4 tiles, bits 2–3 of the lane select the tile and bits 0–1 and 4 its row.
    M == 32 && return lane % 4 + lane ÷ 16 * 4 + lane ÷ 4 % 4 * 8, e
    return lane ÷ 4 + 8 * (e ÷ p % (M ÷ 8)), p * (lane % 4) + e % p + 4p * (e ÷ (p * M ÷ 8))
end

# B uses the instruction's transposed coordinates and eight output columns.
@inline function warp_b_position(lane, e, per, rows)
    row, k = warp_position(lane, e, per, rows)
    return k, row % 8
end

# C holds two consecutive elements of a row.
@inline function warp_c_position(lane, e, M, TC)
    row, col = warp_position(lane, e, 2, M)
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
        (Float16, Float32, "f32.f32", MXUVec{2, Float16}, Float32, HALF),
        (Float16, Float16, "f16.f16", MXUVec{2, Float16}, MXUVec{2, Float16}, HALF),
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
    # Each B word of several elements holds consecutive K rows of one column.
    column = pa > 1 ? MXUColumn : identity
    for ((M, N, K), _) in shapes
        m = M == 32 ? 8 : M   # the rows of the instruction, of which a warp computes `M ÷ m`
        na, nb, nc = M * K ÷ 32pa, K * (M ÷ m) ÷ 4pa, M ÷ 4pc
        cfg = MXU{M, K, TA, TC}
        multiply = Val(Symbol("llvm.nvvm.mma.m$(m)n$(N)k$K.row.col.$name"))
        @eval begin
            @inline mxu_operand(::$cfg, ::Val{:a}, lane) = MXURegisterLayout(
                $TA, NTuple{$na, $RA}, e -> warp_position(lane, e, $pa, $M)
            )
            @inline mxu_operand(::$cfg, ::Val{:b}, lane) = MXURegisterLayout(
                $TA, NTuple{$nb, $RA}, $column(e -> warp_b_position(lane, e, $pa, $(8M ÷ m)))
            )
            @inline mxu_operand(::$cfg, ::Val{:c}, lane) = MXURegisterLayout(
                $TC, NTuple{$nc, $RC}, e -> warp_c_position(lane, e, $M, $TC)
            )
            @inline mxu_muladd(::$cfg, a, b, c) = warp_mma($multiply, typeof(c), a..., b..., c...)
        end
    end
end

# Assembly reads a 32-bit B word. LLVM would merge a vector load with the element loads of the
# fallback that the same load chooses at run time, into one load of their smaller alignment.
@inline KA.mxu_load_vector(::Type{R}, p::Core.LLVMPtr{T, AS.Global}) where {R <: Union{Int32, MXUVec{2, Float16}}, T} =
    reinterpret(R, @asmcall("ld.global.b32 \$0, [\$1];", "=r,l", UInt32, Tuple{UInt64}, UInt64(UInt(p))))

## SM100 tcgen05 whole-workgroup operations

# A native schedule reserves N TMEM columns for C and stages Depth consecutive
# K terms. The caller owns the tile.
struct SM100MMA{Depth} end
const SM100Config{M, N, K, TA, TC, D} = MXUConfig{M, N, K, TA, TC, 32, SM100MMA{D}}
const SM100Workspace{M, N, K, TA, TC} = KA.MXUWorkspace{<:SM100Config{M, N, K, TA, TC}}
# SM90's wgmma reads the same shared A/B panels. Each warpgroup is a unit that keeps a
# 64×Columns piece of C in registers.
struct SM90MMA{Depth, Columns} end
const SM90Config{M, N, K, TA, TC, D, Columns} = MXUConfig{M, N, K, TA, TC, 32, SM90MMA{D, Columns}}
const SM90Workspace{M, N, K, TA, TC} = KA.MXUWorkspace{<:SM90Config{M, N, K, TA, TC}}
const PanelWorkspace = Union{SM100Workspace, SM90Workspace}
@inline KA.mxu_width(::SM100Workspace) = KI.get_local_size().x
@inline KA.mxu_index(::SM100Workspace) = 1
@inline KA.mxu_count(::SM100Workspace) = 1
# The rows, columns and K depth of one unit's operation.
@inline geometry(::SM100Config{M, N, K, TA, TC, D}) where {M, N, K, TA, TC, D} = (M, N, D)
@inline geometry(::SM90Config{M, N, K, TA, TC, D, Columns}) where {M, N, K, TA, TC, D, Columns} = (64, Columns, D)
@inline shared_address(array) = UInt(pointer(array)) % UInt32
# Side-effecting PTX that orders memory, with UInt32 register operands.
macro ptx(asm, args...)
    constraints, types = join([fill("r", length(args)); "~{memory}"], ","), fill(:UInt32, length(args))
    return esc(:(@asmcall($asm, $constraints, true, Cvoid, Tuple{$(types...)}, $(args...))))
end

# A panel holds the declared K, at most 128 as validated on B200 and Hopper.
const PANEL_DEPTH = 128
# The A and B panels of a tile fit a block's static shared memory.
panels_fit(M, N, K, TA) = K <= PANEL_DEPTH &&
    (M + N) * K * sizeof(TA) <= CUDACore.attribute(CUDACore.device(), CUDACore.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)

# A panel holds the declared K in whole K16 steps, for a validated tile and workgroup size.
function sm100_depth(M, N, K, items)
    iszero(K % 16) && K <= PANEL_DEPTH || return nothing
    return (M, N) == (64, 64) || (M, N, items) in ((128, 128, 256), (128, 256, 256), (128, 256, 384)) ? K : nothing
end

function supports_tcgen05()
    dev = CUDACore.device()
    return CUDACore.capability(dev) == v"10.0" &&
        CUDACore.compiler_config(dev).params.sm in (CUDACore.SMVersion("100a"), CUDACore.SMVersion("100f"))
end

# The columns N of wgmma's m64nNk16 shapes for FP16 → FP32.
const SM90_COLUMNS = 8:8:256
# Each thread's share of a block's registers, at most what a thread can address, less the 32
# that ptxas needed besides a wgmma piece's accumulators on an H100.
KA.mxu_accumulator_registers(b::CUDABackend, threads) =
    min(KA.mxu_registers(b), CUDACore.attribute(CUDACore.device(), CUDACore.DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK) ÷ threads) - 32

# Each warpgroup holds one piece, of the narrowest wgmma that fits, and shares the FP16 panels as
# on SM100. Otherwise the tile uses mma.sync.
function sm90_mma(b, M, N, K, items)
    panels_fit(M, N, K, Float16) || return nothing
    shape = KA.mxu_unit_shape(b, (M, N, K), items, WGMMAS)
    return isnothing(shape) ? nothing : SM90MMA{K, shape[2]}
end
function supports_wgmma()
    dev = CUDACore.device()
    return CUDACore.capability(dev) == v"9.0" && CUDACore.compiler_config(dev).params.sm == CUDACore.SMVersion("90a")
end

# The validated precision, FP16 → FP32.
function KA.mxu_instruction(b::CUDABackend, tile::Type{<:MXUConfig{M, N, K, Float16, Float32}}, ::Val{T}, declarations::Integer) where {M, N, K, T}
    depth = declarations == 1 && T >= 128 && supports_tcgen05() ? sm100_depth(M, N, K, T) : nothing
    isnothing(depth) || return SM100MMA{depth}
    native = declarations == 1 && supports_wgmma() ? sm90_mma(b, M, N, K, T) : nothing
    return isnothing(native) ? KA.mxu_register_instruction(b, tile) : native
end
# One work-item issues the K16 multiplies for the entire workgroup's accumulator.
@inline function issue_mma!(::SM100Config{M, N, K, Float16, Float32, D}, base, a, b) where {M, N, K, D}
    # FP32 C, FP16 A and B, MN-major A, then the instruction's N and M.
    descriptor = UInt32((1 << 4) | (0 << 7) | (0 << 10) | (1 << 15) | ((N ÷ 8) << 17) | ((M ÷ 16) << 24))
    for k in 0:16:(D - 1)
        @asmcall(
            "{ .reg .pred p; setp.eq.u32 p, 0, 0; tcgen05.mma.cta_group::1.kind::f16 [\$0],
                 \$1, \$2, \$3, {\$4,\$4,\$4,\$4}, p; }",
            "r,l,l,r,r,~{memory}", true, Cvoid, Tuple{UInt32, UInt64, UInt64, UInt32, UInt32},
            base, a + UInt64(k), b + UInt64(k * sizeof(Float16) ÷ 16 * N), descriptor, UInt32(0)
        )
    end
    return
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
# The 16-byte vectors from the first element to element (i, j), with i at the start of a vector.
@inline function offset(panel::SM100Panel{Rows, Cols}, i, j) where {Rows, Cols}
    _, col, vector = panel_index(panel, i, j)
    return UInt64((vector - 1) * Cols + col - 1)
end
Base.@propagate_inbounds Base.getindex(panel::SM100Panel, i::Int, j::Int) = panel.data[panel_index(panel, i, j)...]
Base.@propagate_inbounds function Base.setindex!(panel::SM100Panel, value, i::Int, j::Int)
    panel.data[panel_index(panel, i, j)...] = value
    return panel
end
@inline function SM100Panel{Rows, Cols, Threads}(backing, ::Type{T}, leading, outer, version) where {Rows, Cols, Threads, T}
    width = 16 ÷ sizeof(T)
    ptr = reinterpret(Core.LLVMPtr{T, AS.Shared}, pointer(backing))
    data = CuDeviceArray{T, 3, AS.Shared}(ptr, (width, Cols, Rows ÷ width))
    descriptor = UInt64(shared_address(backing) >> 4) | (UInt64(leading) << 16) | (UInt64(outer) << 32) | (UInt64(version) << 46)
    return SM100Panel{Rows, Cols, Threads, T}(data, descriptor)
end
# Both instructions read an MN-major A and a K-major B of 16-byte vectors, without swizzling.
# The descriptor version, bit 46, is 1 on SM100 and 0 on SM90.
@inline function panels(cfg::MXUConfig{M, N, K, TA}, ::Val{threads}, version) where {M, N, K, TA, threads}
    _, _, depth = geometry(cfg)
    a = SM100Panel{M, depth, threads}(KI.localmemory(UInt128, Val(M * depth * sizeof(TA) ÷ 16)), TA, 8, depth, version)
    b = SM100Panel{depth, N, threads}(KI.localmemory(UInt128, Val(N * depth * sizeof(TA) ÷ 16)), TA, N, 8, version)
    return a, b
end

# @mxumem declares the workgroup's aligned A/B panels and completion state in shared memory.
# The first warp reserves C in TMEM. At exit KA invalidates the barrier and releases those columns.
@inline function KA.mxu_storage(cfg::SM100Config{M, N}, threads::Val) where {M, N}
    control = KI.localmemory(UInt32, Val((2,)))  # TMEM base and barrier phase
    barrier = KI.localmemory(UInt64, Val((1,)))
    a, b = panels(cfg, threads, 1)
    thread = KI.get_local_id().x
    if thread <= 32
        @ptx("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [\$0], \$1;
                     tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;", shared_address(control), UInt32(N))
    end
    if thread == 1
        @inbounds control[2] = 0
        @ptx("mbarrier.init.shared::cta.b64 [\$0], 1;", shared_address(barrier))
    end
    KI.barrier()
    return (; control, barrier, a, b)
end
@inline function KA.mxu_release(work::SM100Workspace{M, N}) where {M, N}
    KI.barrier()
    thread = KI.get_local_id().x
    if thread == 1
        @ptx("mbarrier.inval.shared::cta.b64 [\$0];", shared_address(work.storage.barrier))
    end
    if thread <= 32
        base = @inbounds work.storage.control[1]
        @ptx("tcgen05.dealloc.cta_group::1.sync.aligned.b32 \$0, \$1;", base, UInt32(N))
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
        @ptx("tcgen05.wait::ld.sync.aligned;")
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
@inline function c_chunks(work::KA.MXUWorkspace{<:SM100Config{M, N}, S, Threads}, base) where {M, N, S, Threads}
    warp, lane = divrem(KI.get_local_id(Int32).x - 1, 32)
    unit, band = divrem(warp, 4)
    units, span = Threads ÷ 128, 128 * 16 ÷ M
    columns = (unit * span + 1):(units * span):N
    address(col) = reinterpret(TMEMPointer, UInt(base + (UInt32(band) << 21) + UInt32(col - 1)))
    chunks = ((address(col), q -> tmem_position(work.cfg, band, lane, col, q)) for col in columns)
    return unit < units, chunks
end
@inline function full_c(C, ::SM100Config{M, N, K, TA, TC}) where {M, N, K, TA, TC}
    full = size(C) == (M, N) && eltype(C) === TC && firstindex(C, 1) == firstindex(C, 2) == 1
    return full ? Val(true) : Val(false)
end

# A dense global matrix gives the address and byte stride of the panel's source vectors.
@inline KA.mxu_dense(X::CUDACore.Const) = KA.mxu_dense(X.a)
@inline KA.mxu_dense(X::CuDeviceMatrix{T, AS.Global}) where {T} = KA.MXUDense(pointer(X), sizeof(T) * size(X, 1), size(X))
@inline function vector_source(dest, X, i, j)
    eltype(X) === eltype(dest) && firstindex(X, 1) == firstindex(X, 2) == 1 || return nothing
    i - 1 + size(dest, 1) <= size(X, 1) && j - 1 + size(dest, 2) <= size(X, 2) || return nothing
    D = KA.mxu_dense(X)
    isnothing(D) && return nothing
    src, ld = D.first + sizeof(eltype(X)) * (i - 1) + (j - 1) * D.stride, UInt(D.stride)
    iszero((UInt(src) | ld) & 15) || return nothing  # align the first vector and each column
    return reinterpret(Core.LLVMPtr{UInt128, AS.Global}, src), ld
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
@inline KA.mxu_operation(work::PanelWorkspace) = (work, geometry(work.cfg))
@inline mxu_load_c(work::SM100Workspace, C, i, j) = mxu_load_c(work, C, i, j, KA.mxu_initial(work, Val(:c)))
# The barrier phase comes from the area, which tracks every multiply since entry.
@inline function mxu_load_c(work::SM100Workspace{M, N, K, TA, TC}, C, i, j, old::NamedTuple) where {M, N, K, TA, TC}
    base, phase = old.base, old.phase
    full = full_c(C, work.cfg)
    active, chunks = c_chunks(work, base)
    if active  # surplus warps still stage operands and participate in workgroup barriers
        for (address, position) in chunks
            values = mxu_load_values(position, TC, C, Val(16), full)
            tmem_store(address, reinterpret(TMEMWords, values), work.cfg)
        end
        @ptx("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;")
    end
    return (; base, phase)
end
@inline mxu_operand(work::PanelWorkspace, ::Val{:a}) = work.storage.a
@inline mxu_operand(work::PanelWorkspace, ::Val{:b}) = work.storage.b
# The areas are the two panels and the reserved TMEM columns.
@inline KA.mxu_initial(work::SM100Workspace, side::Union{Val{:a}, Val{:b}}) = mxu_operand(work, side)
@inline KA.mxu_initial(work::SM100Workspace, ::Val{:c}) = (; base = @inbounds(work.storage.control[1]), phase = @inbounds(work.storage.control[2]))
@inline KA.mxu_wait(::PanelWorkspace) = (CG.pipeline_commit(); CG.pipeline_wait_prior(Val(0)); nothing)
# Every work-item's copies are complete and visible to the asynchronous proxy that reads the panels.
@inline panels_ready(work) = (KA.mxu_wait(work); @ptx("fence.proxy.async.shared::cta;"); KI.barrier())
@inline function mxu_muladd(work::SM100Workspace, a::SM100Panel, b::SM100Panel, c::NamedTuple)
    panels_ready(work)
    if KI.get_local_id().x == 1
        barrier = pointer(work.storage.barrier)
        @ptx("tcgen05.fence::after_thread_sync;")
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
    active, chunks = c_chunks(work, acc.base)
    active || return nothing
    full = full_c(C, work.cfg)
    @ptx("tcgen05.fence::after_thread_sync;")
    for (address, position) in chunks
        values = reinterpret(NTuple{16, TC}, tmem_load(address, work.cfg))
        mxu_store_c_values!(position, C, values, full)
    end
    @ptx("tcgen05.fence::before_thread_sync;")
    return nothing
end

## SM90 wgmma warpgroup operations

# One warpgroup's native instruction: a K16 step of m64nNk16 from shared-memory descriptors.
const WGMMA{N, TA, TC} = MXUConfig{64, N, 16, TA, TC, 128, CUDABackend}
# The FP16 → FP32 instructions, narrowest first, so that the warpgroups share the tile.
const WGMMAS = Tuple(WGMMA{N, Float16, Float32}() for N in SM90_COLUMNS)
@inline warpgroup(::SM90Config{M, N, K, TA, TC, D, Columns}) where {M, N, K, TA, TC, D, Columns} = WGMMA{Columns, TA, TC}()
# Each warp holds mma.sync's 16-row C layout, repeated over the N columns.
@inline mxu_operand(::WGMMA{N, TA, TC}, ::Val{:c}, lane) where {N, TA, TC} =
    MXURegisterLayout(TC, NTuple{N ÷ 2, TC}, e -> warp_c_position(lane % 32, e, 16, TC) .+ (16(lane ÷ 32), 0))

# Each shape takes C as wgmma reads it, one Float32 per "f" register, like mma.sync's FP32 C.
# The fence and the wait pass C through, so LLVM keeps every other access to C outside them.
# C's elements are listed: inference resolves a splat of at most 32 elements, and N = 256 has 128.
for columns in SM90_COLUMNS
    H = columns ÷ 2
    C, registers = :(NTuple{$H, Float32}), join(("\$$i" for i in 0:(H - 1)), ",")
    outputs, tied, values = join(fill("=f", H), ","), join(0:(H - 1), ","), [:(c[$i]) for i in 1:H]
    @eval begin
        @inline wgmma_fence(c::$C) = @asmcall("wgmma.fence.sync.aligned;", $"$outputs,$tied,~{memory}", true, $C, $C, $(values...))
        # MN-major A, K-major B, D = A * B + D
        @inline mxu_muladd(::WGMMA{$columns, Float16, Float32}, a, b, c::$C) = @asmcall(
            $"{ .reg .pred p; setp.eq.u32 p, 0, 0; wgmma.mma_async.sync.aligned.m64n$(columns)k16.f32.f16.f16 {$registers}, \$$H, \$$(H + 1), p, 1, 1, 1, 0; }",
            $"$outputs,l,l,$tied,~{memory}", true, $C, Tuple{UInt64, UInt64, Vararg{Float32, $H}}, a, b, $(values...)
        )
        @inline wgmma_wait(c::$C) = @asmcall(
            "wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;", $"$outputs,$tied,~{memory}", true, $C, $C, $(values...)
        )
    end
end

# Units are warpgroups, so launches pad to them. KA gives each its piece, lane and C's transfers.
@inline KA.mxu_width(cfg::SM90Config) = KA.mxu_width(warpgroup(cfg))
@inline mxu_load_c(work::SM90Workspace, C, i, j) = mxu_load_c(warpgroup(work.cfg), C, i, j)
@inline mxu_store!(work::SM90Workspace, C, i, j, c) = mxu_store!(warpgroup(work.cfg), C, i, j, c)

# The units share the panels. Every work-item copies its part of the whole region, and a unit's
# operand is the descriptor from its origin. A unit whose piece lies outside the region skips its
# multiply, so the loads hold the barriers: after every unit's last read and after the copies.
@inline function KA.mxu_storage(cfg::SM90Config, threads::Val)
    a, b = panels(cfg, threads, 0)
    return (; a, b)
end
@inline KA.mxu_initial(work::SM90Workspace, side::Union{Val{:a}, Val{:b}}) = mxu_operand(work, side).descriptor
@inline function shared_operand(work, panel, X, i, j)
    KI.barrier()
    mxu_load_operand(panel, X, 1, 1)
    panels_ready(work)
    return panel.descriptor + offset(panel, i, j)
end
@inline KA.mxu_load_a(work::SM90Workspace, A, i, k) = shared_operand(work, mxu_operand(work, Val(:a)), A, i, k)
@inline KA.mxu_load_b(work::SM90Workspace, B, k, j) = shared_operand(work, mxu_operand(work, Val(:b)), B, k, j)
# Unrolled, so that no copy of C lies between the fence and the wait.
@inline function mxu_muladd(work::SM90Workspace, a::UInt64, b::UInt64, c)
    instruction, (_, _, depth) = warpgroup(work.cfg), geometry(work.cfg)
    A, B = mxu_operand(work, Val(:a)), mxu_operand(work, Val(:b))
    c = wgmma_fence(c)
    KA.Extras.@unroll for k in 1:16:depth
        c = mxu_muladd(instruction, a + offset(A, 1, k), b + offset(B, k, 1), c)
    end
    return wgmma_wait(c)
end

end
