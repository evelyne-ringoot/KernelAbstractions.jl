# NVIDIA MXU design briefs

- [brief_blackwell_v1.md](#brief-blackwell-v1)
- [brief_blackwell_v2.md](#brief-blackwell-v2) — rejected because of complexity
- [brief_blackwell_v3.md](#brief-blackwell-v3)
- [brief_blackwell_v5.md](#brief-blackwell-v5)
- [proposal_nvidia_mxu_abstraction.md](#proposal-nvidia-mxu-abstraction)

<a id="brief-blackwell-v1"></a>

<!-- BEGIN brief_blackwell_v1.md -->
# Hopper and Blackwell: `wgmma` and `tcgen05`, version 1 (open question)

Addition to `brief_hardware_agents.md`, which you read first. This version asks for your own
proposal. [brief_blackwell_v2.md](nvidia_design.md#brief-blackwell-v2) is the alternative: it hands you a proposed design to check.
You get one of the two.

These are not just more glue. Treat the descriptions below as a starting point to verify
against NVIDIA's PTX ISA documentation, not as facts: they were written without access to
such hardware.

| | `mma` (wired) | `wgmma` (Hopper) | `tcgen05` (Blackwell) |
|---|---|---|---|
| executed by | one warp, 32 threads | a warp group, 4 warps | issued by a single thread for the block |
| operands | each thread's registers | mainly shared memory, via a descriptor | shared memory via descriptors |
| result | each thread's registers | registers of the warp group | "tensor memory", allocated and copied out separately |
| completion | synchronous | asynchronous: commit, then wait | asynchronous, own completion mechanism |

Where that collides with the abstraction:

- **Width.** An MXU is 32 consecutive work-items. These need 128, or the whole workgroup,
  which changes the padding (`hardware_items`), `mxu_index` and `mxu_count`.
- **Staging.** Operands have to be put into shared memory, in a prescribed layout, with a
  synchronization before use. Only a kernel body can allocate `@localmem` and place
  `@synchronize`; the five MXU functions cannot do it internally.
  `examples/tensor_matmul_shared.jl` shows MXU blocks staged in shared memory by the
  kernel. With a 3-D `@localmem` array and `mxu_localmem(cfg, array)` every MXU of a
  workgroup has its own matrix there (static workgroup size needed). That solves where
  each warp group would stage; it does not solve the layout the descriptor prescribes, the
  descriptor itself, or the width of 128.
- **Edges.** "Elements beyond the matrix are zero" has to happen while staging, not per
  thread at load time.
- **Completion.** `mxu_muladd` returns a block; an asynchronous instruction has no direct
  counterpart.

What is wanted:

1. Establish the facts from documentation and by experiment: which instructions your
   device accepts (does sm_100 still accept `wgmma`?), their operands and layouts, minimum
   PTX version, what LLVM's NVPTX back-end and CUDA.jl can emit (there may be no
   intrinsics, in which case inline assembly or patched PTX may be needed). Start with a
   hand-written PTX kernel that multiplies one block correctly against a CPU reference.
2. Propose how it fits the abstraction with the least new surface: for example a
   configuration whose width is the warp group or the workgroup, and a staged-operand form
   of the load functions. State what it would change for existing kernels (it should be
   nothing).
3. Only then prototype in the tree, measure against the `mma` path on the same GPU, and
   report. If it does not fit without a larger redesign, say so with the reasons; that is
   a valid outcome.


<!-- END brief_blackwell_v1.md -->

---

<a id="brief-blackwell-v2"></a>

The owner rejected version 2 because of complexity.

<!-- BEGIN brief_blackwell_v2.md -->
# Hopper and Blackwell: `wgmma` and `tcgen05`, version 2 (proposed design to check)

Addition to `brief_hardware_agents.md`, which you read first. This version hands you a
proposed design to check. [brief_blackwell_v1.md](nvidia_design.md#brief-blackwell-v1) is the alternative: it asks for your own
proposal without one. You get one of the two.

These are not just more glue. Treat the descriptions below as a starting point to verify
against NVIDIA's PTX ISA documentation, not as facts: they were written without access to
such hardware.

| | `mma` (wired) | `wgmma` (Hopper) | `tcgen05` (Blackwell) |
|---|---|---|---|
| executed by | one warp, 32 threads | a warp group, 4 warps | issued by a single thread for the block |
| operands | each thread's registers | mainly shared memory, via a descriptor | shared memory via descriptors |
| result | each thread's registers | registers of the warp group | "tensor memory", allocated and copied out separately |
| completion | synchronous | asynchronous: commit, then wait | asynchronous, own completion mechanism |

The proposed fit below is the design direction agreed with the owner on 2026-12-07. None
of it is implemented and none of it was tried on hardware: your job is to confirm or
refute it. Two requirements are fixed: existing kernels do not change (the same MXU
functions and `mxu_sync`, see below; nothing specific to this hardware), and any number of work-items per
workgroup stays possible.

**Two families of instructions.** `mma.sync`, AMD's WMMA and the software path are
*thread-owned*: every thread loads its own elements into its own registers
(`mxu_get`, zero beyond the matrix) and stores them (`mxu_set!`), so matrix edges cost
nothing. `wgmma` and `tcgen05` are *block loads*: the operands are whole blocks in shared
memory, in a layout the instruction prescribes. Those need staging, planned as a second
low-level file (`src/mxu_coop.jl`, plain helpers that a backend's glue calls) next to the
thread-owned one; `mxu.jl` keeps what is shared and `mxu_blocks.jl` works on both. The
same file is meant to serve Metal and, later, OpenCL's cooperative matrices.

**The MXU is 128 work-items.** For these instructions call four consecutive warps one
MXU, also for `tcgen05`, where really one thread issues the instruction. The width is
already a parameter of `MXUConfig`, and the launch already pads workgroups to whole MXUs
(`hardware_items`), so `mxu_index`, `mxu_count`, `mxu_blocks` and `mxu_localmem` follow.
A workgroup may hold several MXUs, as now. The one change in shared code: `mxu_config`
takes the width from the sub-group size today; the backend has to be able to state it per
instruction.

**Staging, per block.** The load functions write the block into the MXU's scratch slot in
shared memory: every thread of the MXU writes its share of the elements in the
descriptor's layout, zero beyond the matrix (this is where edges are handled), then a
barrier. Every block is staged, edge or interior alike. The scratch is sized at compile
time from the static workgroup size (workgroup size ÷ 128 slots per operand); a dynamic
workgroup size is an error for these configurations, as it is for `mxu_localmem`.

**The barrier.** `KI.sub_group_barrier()` exists (`lib/KernelInterface/src/device.jl`;
that directory must stay untouched), but a sub-group is a warp, not 128 work-items, and
there is no primitive of that scope. The ordinary workgroup barrier is expected to be
valid instead: staging is unconditional, and `mxu_blocks` gives every MXU of a workgroup
equally many blocks and the same `k` loop, so all work-items of the workgroup reach the
same barriers. Check this claim, in particular for a kernel that loops over blocks
without `mxu_blocks`. (PoCL is the same case from the other side: it executes sub-group
barriers as workgroup barriers, `KI.supports_independent_subgroups` is `false` there.)

**The result.** `mxu_fill` returns a handle instead of register values: for `tcgen05` it
names the MXU's slice of tensor memory, for `wgmma` it holds the warp group's accumulator
registers. `mxu_muladd` issues the instruction and returns the handle. `mxu_store!` reads
the result back into each thread's registers (`tcgen05.ld` per warp) and stores with the
existing `mxu_set!`, so stores at the matrix edge need nothing new.

**Tensor memory: once per workgroup, by the launch.** Treat it like the shared memory
behind `mxu_localmem`: one allocation per workgroup, sized from the static workgroup size,
of which every MXU uses the slice of its `mxu_index`. Unlike shared memory it has to be
requested and given back by instructions, and it cannot be an array for the user. A
kernel has no exit hook, so the launch provides one: `mxu_launch`
(`src/backend_launch.jl`) already has the kernel function and the configuration, and only
runs for kernels with an `MXUConfig`. It would wrap the function,

    struct MXUKernel{F}; f::F; end
    @inline function (k::MXUKernel)(ctx, args...)
        mxu_enter(ctx, args...)    # nothing by default; here: allocate, then a barrier
        k.f(ctx, args...)
        mxu_exit(ctx, args...)     # nothing by default; here: a barrier, then free
        return nothing
    end

so that an early `return` in the body still frees, padded work-items reach both barriers,
and other kernels and backends are unaffected. To check: that the backends accept the
wrapper in place of the function, what the allocation rules are (who may allocate and
free, the granularity, how many MXUs fit a workgroup), and what a kernel that aborts with
an error leaves behind.

**Asynchrony: `mxu_sync`.** The owner decided (2026-12-07) that the API models every MXU
as possibly asynchronous: `mxu_muladd` may return before the multiplication has
finished, and a kernel calls `c = mxu_sync(cfg, c)` before `mxu_store!`. Where the
instruction is synchronous this is nothing in the generated code; for `tcgen05` and
`wgmma` it is the wait before the read-back. (Being added to the tree by another agent;
if it is not there when you start, say so.) Waiting after every multiply would make the
instruction synchronous and give away what it offers, so inside the loop the only wait is
before a scratch slot is overwritten: with two alternating scratch slots per operand, the
multiply of step `k` runs while step `k + 1` is staged. Completion is tracked by an
mbarrier in the MXU's shared slot (`tcgen05.commit`; `wgmma.commit_group` /
`wgmma.wait_group` on Hopper); the handle that `mxu_muladd` returns carries the step
parity. A larger `K` factor adds a second lever: several multiplies issued back to back
for one staging and one wait.

**Shared memory and barriers inside the MXU functions.** `@localmem` and `@synchronize`
are no more than `KI.localmemory(T, Val(dims))` and `KI.barrier()`, so the load functions
can call these directly. Mind what `KI.localmemory` documents: a function containing the
call, when called from several places, may get the same memory at each of them or
different memory, depending on inlining. So don't rely on either: let the handle that a
load returns carry the memory it staged into.

What is wanted, in this order:

1. Facts, from NVIDIA's PTX ISA documentation and by experiment: which instructions your
   device accepts (does sm_100 still accept `wgmma`?), operands, descriptor and
   shared-memory layouts, minimum PTX version, the rules of tensor-memory allocation, and
   what LLVM's NVPTX back-end and CUDA.jl can emit (there may be no intrinsics: inline
   assembly or patched PTX). Start with a hand-written PTX kernel that multiplies one
   block correctly against a CPU reference.
2. Test the proposed fit against those facts, point by point: MXU of 128 with several per
   workgroup, staging and the workgroup barrier, the handle, tensor memory by the launch, the
   deferred wait with two slots. For each: holds, holds with a change (which), or fails
   (why). State what it would change for existing kernels; it should be nothing.
3. Only then prototype in the tree, with the smallest diff that works, measure against
   the `mma` path on the same GPU for the default block and for factors, and report. If
   it does not fit without a larger redesign, say so with the reasons; that is a valid
   outcome.


<!-- END brief_blackwell_v2.md -->

---

<a id="brief-blackwell-v3"></a>

<!-- BEGIN brief_blackwell_v3.md -->
# Hopper and Blackwell: `wgmma` and `tcgen05`, version 3 (simple design to check)

Addition to `brief_hardware_agents.md`, which you read first. [brief_blackwell_v1.md](nvidia_design.md#brief-blackwell-v1) is
the open question, [brief_blackwell_v2.md](nvidia_design.md#brief-blackwell-v2) an earlier, more complicated design kept for
reference, this version 3 a simpler one. All versions are proposals of equal standing; you get one.

These are not just more glue. Treat the descriptions below as a starting point to verify
against NVIDIA's PTX ISA documentation, not as facts: they were written without access to
such hardware.

| | `mma` (wired) | `wgmma` (Hopper) | `tcgen05` (Blackwell) |
|---|---|---|---|
| executed by | one warp, 32 threads | a warp group, 4 warps | issued by a single thread for the block |
| operands | each thread's registers | mainly shared memory, via a descriptor | shared memory via descriptors |
| result | each thread's registers | registers of the warp group | "tensor memory", allocated and copied out separately |
| completion | synchronous | asynchronous: commit, then wait | asynchronous, own completion mechanism |

The design below is the direction the owner decided on. None of it is implemented and
none of it was tried on hardware: your job is to confirm or refute it.

**Where things stand.** An H100 or a B200 already runs every MXU kernel through
`mma.sync`, the path wired for all generations; we never ran it on either. Whether
`tcgen05` or `wgmma` under this abstraction is faster than that is unknown, and it is the
main thing to measure: on Ada most of the time goes into loading the data, not into
multiplying.

## The design

**The abstraction is unchanged.** On any hardware a kernel is

```julia
@kernel function matmul!(C, @Const(A), @Const(B), cfg)
    @uniform for (i, j) in mxu_blocks(cfg, C)   # the blocks of `C` of this MXU
        c = mxu_fill(cfg, 0)
        for k in 1:mxu_shape(cfg)[3]:size(A, 2)
            a = mxu_load_a(cfg, A, i, k)
            b = mxu_load_b(cfg, B, k, j)
            c = mxu_muladd(cfg, a, b, c)
        end
        mxu_store!(cfg, C, i, j, c)
    end
end
```

`a`, `b` and `c` are opaque values that the kernel only passes on. There is no new API
function and no new argument, existing kernels do not change, and any number of
work-items per workgroup stays possible.

**What each function does.** Only the glue differs:

| | Ada and earlier: `mma.sync` (wired today) | Blackwell: `tcgen05` (proposed) |
|---|---|---|
| `mxu_load_a`, `mxu_load_b` | each thread reads its elements into registers | lazy: only note "block of `A` at `(i, k)`" |
| `mxu_muladd` | the instruction | stage both blocks, barrier, one thread issues the multiply, wait until it is complete |
| `mxu_fill` | the value in registers | names the MXU's slice of tensor memory |
| `mxu_store!` | each thread writes its registers to `C` | threads read tensor memory back (`tcgen05.ld`), then write to `C` as today |

The lazy loads are exactly those of the software path (`SoftMXU` in `src/mxu.jl`): a load
returns the matrix and the position, and `mxu_muladd` does the work. Staging means: the
threads of the MXU copy both blocks into the MXU's staging area in shared memory, in the
layout the instruction prescribes, with zeros beyond the matrix. This is where matrix
edges are handled. `mxu_store!` writes with the existing per-thread `mxu_set!`, so stores
at the edge need nothing new.

**Hopper (`wgmma`)** is analogous, with the result in the registers of the warp group
instead of tensor memory: `mxu_fill` and `mxu_store!` stay close to today's.

**What the glue needs inside.** One staging area per operand, with one slot per MXU of
the workgroup, used only inside `mxu_muladd`. It is declared with
`KI.localmemory(T, Val(dims))`, which is what `@localmem` expands to; the barrier is
`KI.barrier()`, which is what `@synchronize` expands to. Both are in
`lib/KernelInterface/src/device.jl`; that directory must not be modified. The area is
sized at compile time from the static workgroup size, and a dynamic workgroup size is an
error for such a configuration, as it already is for `mxu_localmem`.

**Change 1 in shared code: the MXU is 128 work-items.** For these instructions an MXU is
four consecutive warps, also for `tcgen05`, where really one thread issues. The width is
already a parameter of `MXUConfig`, and the launch already pads workgroups to whole MXUs
(`hardware_items` in `src/backend_launch.jl`), so `mxu_index`, `mxu_count`, `mxu_blocks`
and `mxu_localmem` follow. But `mxu_config` takes the width from the sub-group size
today: the backend has to be able to state it per instruction.

**Change 2 in shared code: tensor memory, once per workgroup.** It is allocated once per
workgroup, and each MXU uses the slice of its index within the workgroup. A kernel has no
exit hook, so the launch provides one. `mxu_launch` in `src/backend_launch.jl` already
has the kernel function and the configuration, and only runs for kernels with an
`MXUConfig`; the launch would wrap the function:

```julia
struct MXUKernel{F}; f::F; end
@inline function (k::MXUKernel)(ctx, args...)
    mxu_enter(ctx, args...)    # nothing by default; here: allocate, then a barrier
    k.f(ctx, args...)
    mxu_exit(ctx, args...)     # nothing by default; here: a barrier, then free
    return nothing
end
```

To check: that the backends accept the wrapper in place of the function, the allocation
rules of tensor memory (who may allocate and free, the granularity, how much there is),
and what a kernel that aborts with an error leaves behind.

**The barrier.** There is no barrier of 128-work-item scope: `KI.sub_group_barrier()` is
per warp. The ordinary workgroup barrier is expected to be valid instead, because every
multiply stages unconditionally, and `mxu_blocks` gives every MXU of a workgroup equally
many blocks and the same `k` loop, so all work-items of a workgroup reach the same
barriers. Check this claim, in particular for kernels that loop over blocks without
`mxu_blocks`.

**Open question for you: how to keep the asynchrony.** Waiting inside `mxu_muladd` makes
the instruction synchronous: the threads stand still while the unit multiplies, which is
what `wgmma` and `tcgen05` were designed to avoid. The design accepts that to stay simple.
We want your answer to: how could the multiply overlap with the threads' work (staging
the next blocks, at least) without a hardware-specific concept in the user's kernel, and
is it worth it? Give a measurement of what the wait costs first (the same kernel with the
wait where the design puts it, against the latest point that is still correct), then the
least complicated way to recover it. Ideas considered so far, none tried and none
decided: two alternating staging areas, with the wait moved to just before an area is
overwritten and before `mxu_store!` reads the result; several multiplies issued back to
back for one staging through a larger `K` factor; an explicit function that the kernel
calls before the store (it was added to the API and removed again, because it puts the
hardware's timing into every kernel). Say which of these, or what else, the hardware
facts support, and what each would change for existing kernels.

The helper "copy a block into shared memory with zeros at the edge" could later be shared
with Metal; no file is planned for it now.

## Where the current source needs a look

Found when reading the tree against this design; settle them in step 2 below.

- `mxu_launch` only returns the launch mode. The function that is compiled is `obj.f` in
  `launch_kernel`, which is also called with `ConstArgs()` (`prepare_arguments`) and
  queried by `uses_collectives` and `unsafe_indices`: the wrapper has to go in where the
  function is compiled, or forward these.
- With `factor` or `shape`, a block is several instructions (`PartMXU` in
  `src/mxu_blocks.jl`): one MXU then holds several accumulators at once, and `mxu_muladd`
  of the instruction is called from several places. So an MXU needs one slice of tensor
  memory per live accumulator, not one, and each call site of `KI.localmemory` may get
  its own memory (see its docstring): the staging area may be multiplied.
- `mxu_fill(cfg, value)` takes any value, not only zero.
- The default launch of `examples/tensor_matmul.jl` gives no workgroup size, which is a
  dynamic one: under this design it would be an error on such a configuration.

## What is wanted, in this order

1. Facts, from NVIDIA's PTX ISA documentation and by experiment: which instructions your
   device accepts (does sm_100 still accept `wgmma`?), operands, descriptor and
   shared-memory layouts, shapes and element types, minimum PTX version, the rules of
   tensor-memory allocation, how completion is waited for, and what LLVM's NVPTX back-end
   and CUDA.jl can emit (there may be no intrinsics: inline assembly or patched PTX).
   Start with a hand-written PTX kernel that multiplies one block correctly against a CPU
   reference.
2. Check the design against those facts, point by point: the unchanged kernel, lazy loads
   and staging inside `mxu_muladd`, the result in tensor memory (registers on Hopper) and
   the store, the MXU of 128 with several per workgroup, tensor memory through the
   wrapper, the workgroup barrier, and the points of the previous section. For each:
   holds, holds with a change (which), or fails (why). State what it would change for
   existing kernels; it should be nothing.
3. Only then prototype in the tree, with the smallest diff that works, measure against
   the `mma.sync` path on the same GPU for the default block and for factors, and report.
   "Does not fit without a larger redesign", with the reasons, is a valid outcome.
4. Answer the open question on keeping the asynchrony (above), with the measurement.

<!-- END brief_blackwell_v3.md -->

---

<a id="brief-blackwell-v5"></a>

<!-- BEGIN brief_blackwell_v5.md -->
# Hopper and Blackwell: `wgmma` and `tcgen05`, version 5 (one coarse call, to check)

Addition to `brief_hardware_agents.md`, which you read first. Earlier versions, of which
you get only this one: v1 is the open question, v2 a complicated design kept for
reference, v3 a simpler design that keeps the five functions. There is no v4. All are
proposals of equal standing. This
version follows [proposal_nvidia_mxu_abstraction.md](nvidia_design.md#proposal-nvidia-mxu-abstraction), which has the facts from NVIDIA's
PTX ISA documentation with a source per claim: read it, and verify what you rely on.

Nothing here is implemented and nothing was tried on such hardware. Your job is to
confirm or refute it. "Does not fit", with the reasons, is a valid outcome.

## The design

**One call is the portable interface.** A kernel that should reach the native instruction
of every device is

```julia
@kernel function matmul!(C, @Const(A), @Const(B), cfg)
    @uniform for (i, j) in mxu_blocks(cfg, C)     # the blocks of C of this MXU
        mxu_muladd!(cfg, C, A, B, i, j)           # block of C += rows of A * columns of B
    end
end
```

The kernel names no register, shared memory, tensor memory, barrier or wait. Elements
beyond a matrix are zero and are not stored, as now. All MXUs of a workgroup reach the
call together, which `mxu_blocks` already guarantees.

**Why not the five functions.** `mxu_fill`, `mxu_load_a`, `mxu_load_b`, `mxu_muladd` and
`mxu_store!` treat a block as a value that the kernel holds. That is true for `mma.sync`,
where a block is in a warp's registers. With `wgmma`, B can only be in shared memory.
With `tcgen05`, A and B are in shared memory and the result is in tensor memory, which
has to be allocated, read back by four warps and freed. A value the kernel can copy,
keep or drop does not describe that.

**What stays.** The five functions remain as they are, as the lower level for units with
registers. Shared code derives the call from them (in the tree since 2026-12-07,
`src/mxu_blocks.jl`):

```julia
@inline function mxu_muladd!(cfg::MXUConfig, C, A, B, i, j)
    c = mxu_fill(cfg, 0)
    for k in 1:mxu_shape(cfg)[3]:size(A, 2)
        c = mxu_muladd(cfg, mxu_load_a(cfg, A, i, k), mxu_load_b(cfg, B, k, j), c)
    end
    mxu_store!(cfg, MXUAdd(C), i, j, c)    # a wrapper whose element store adds
end
```

So the software path, AMD and `mma.sync` on every NVIDIA generation need no change. The
other change in shared code: the backend states the MXU width per instruction (128 here)
where it is the sub-group width today.

**What your backend method does.** It overrides `mxu_muladd!` for its configuration and
owns everything inside:

| Step | Hopper (`wgmma`), MXU = 4 warps | Blackwell (`tcgen05`), MXU = 4 warps |
|---|---|---|
| start | accumulator registers = 0 | first warp of the workgroup allocates tensor memory for all its MXUs and initialises the mbarrier; barrier |
| per step of K: operands | all threads of the MXU copy the blocks of A and B into the MXU's slot of the method's own shared memory (`KI.localmemory`), zeros beyond the matrix; barrier | the same |
| per step of K: multiply | all threads: fence, the multiplies, commit, wait | one thread: the multiplies, commit to the mbarrier, wait; barrier |
| end | each thread adds its accumulator elements into C | all four warps read their part of tensor memory and add into C; barrier; first warp frees tensor memory |

Waiting inside the call that issued the multiply is deliberate: when the call returns,
nothing asynchronous is left, so no such state crosses anything the kernel or the
compiler sees. The barrier is the workgroup's (`KI.barrier()`); there is none for four
warps.

## What we ask of you

1. **Does `mma.sync` run on your device, and how fast?** Task 1 of the general brief. The
   documentation says H100 and B200 accept it. Its speed against the native instruction
   decides how much the native path matters.
2. **Toolchain.** Can CUDA.jl / GPUCompiler emit the targets these instructions need
   (`sm_90a`, `sm_100a`), and does inline PTX with many in/out registers pass through
   Julia's LLVM? The proposal found no LLVM intrinsic for the `wgmma` multiply.
3. **One block, by hand.** A hand-written kernel that multiplies one block correctly
   against a CPU reference, with the steps of the table.
4. **Check the design, point by point:** holds, holds with a change (which), or fails
   (why). In particular:
   - several MXUs in one workgroup each issuing the multiply (Blackwell: the
     documentation does not forbid it, NVIDIA's kernels never do it; if it fails, a
     workgroup has one MXU there);
   - the cost of allocating tensor memory in every call, and whether it blocks other
     workgroups;
   - a kernel that throws leaves tensor memory allocated, which the documentation
     forbids: what happens;
   - whether the plain, unswizzled layout in shared memory works for all element types;
   - the shared memory needed for the largest workgroup (8 MXUs) against the limit;
   - blocks made of several instructions (`factor`, `shape`): the method owns the K loop,
     so how do they map;
   - Blackwell's limit of 512 columns of tensor memory per workgroup.
5. **How to keep the asynchrony.** The design waits after every step of K, which gives
   away the overlap these instructions were built for. Measure what that costs. Then say
   what the least complicated way to recover it is inside the method (it owns the whole K
   loop, so more staging slots and a later wait need no change to kernels), and whether
   it is worth it.
6. Only then prototype in the tree with the smallest diff that works, measure against
   `mma.sync` on the same GPU, and report.

<!-- END brief_blackwell_v5.md -->

---

<a id="proposal-nvidia-mxu-abstraction"></a>

<!-- BEGIN proposal_nvidia_mxu_abstraction.md -->
# One MXU abstraction for three generations of NVIDIA tensor cores

Status: research and design proposal, 2026-12-07. Nothing here was run: no Julia, no GPU.
Marks used throughout: **[P]** read in a primary source (linked), **[I]** my inference from
primary facts, **[R]** recalled, not re-checked. "Not found" means I looked and did not find it.

## Summary

**Recommendation: add one coarser call and make it the portable interface.**

```julia
mxu_muladd!(cfg, C, A, B, i, j)   # C[i:i+M-1, j:j+N-1] += A[i:i+M-1, :] * B[:, j:j+N-1]
```

The kernel author writes a loop over `mxu_blocks(cfg, C)` with this one call in it. The existing
five functions (`mxu_fill`, `mxu_load_a`, `mxu_load_b`, `mxu_muladd`, `mxu_store!`) stay exactly
as they are, as the interface that *register* matrix units implement; shared code derives
`mxu_muladd!` from them in about ten lines (it is the body of today's example kernel). Hopper
and Blackwell backends implement `mxu_muladd!` directly. `mxu_sync` is dropped.

Why, from the facts below:

1. The five-function shape assumes that a block is a **value in the registers of a warp**. That
   is true only for `mma.sync`. With `wgmma`, B can only be in shared memory; with `tcgen05`
   neither A, B nor the accumulator is in registers: A and B are in shared memory, the
   accumulator in tensor memory that has to be allocated, read back by four warps and freed.
   There a block is a *place* with a lifetime bound to the completion of an asynchronous
   instruction. Hiding places behind values needs hidden slots, aliasing rules ("a loaded block
   may be used once", "an accumulator must be stored exactly once") and a scope for
   allocation. Those rules are the complication that signals the wrong level.
2. The only operation with the same meaning on all three generations is memory to memory:
   block of C += block of A × block of B. Everything generation-specific (fragments,
   descriptors, swizzling, tensor memory, fences, commit/wait, mbarriers) then has a lexical
   lifetime inside one call and never appears in the user's kernel.
3. Nothing breaks and almost nothing is added: `mma.sync` is still accepted by sm_90 and
   sm_100 per the PTX ISA, so the existing extension, and the generic `mxu_muladd!` built on
   it, is a correct implementation on all three generations from day one. `wgmma` and
   `tcgen05` paths are per-device optimisations of one method.
4. It is the only shape under which NVIDIA's own kernel designs (staged pipelines, TMA,
   dedicated producer/consumer warps) can be adopted later without touching user kernels,
   because the backend sees both operands and the whole K loop.

What is given up at first: overlap of loading and multiplying, TMA, warp specialisation. What
is given up for good at this level: custom per-k-step code between load and multiply (still
available through the five functions on register units).

The runner-up (keep the accumulator visible: `mxu_fill`, a fused `mxu_muladd(cfg, A, (i,k), B,
(k,j), c)`, `mxu_store!`) is described in section 3.6; it removes the operand problem but keeps
the accumulator problem on Blackwell.

## 1. Facts by generation

Primary source: PTX ISA, current online version (9.x), fetched 2026-12-07 [PTX]. Section
anchors are given per row group.

### 1.1 Overview

| | Ada and earlier: `mma.sync` (`wmma.*`) | Hopper: `wgmma.mma_async` | Blackwell: `tcgen05.mma` |
|---|---|---|---|
| Who executes | all 32 threads of a warp, `.sync.aligned`; undefined if a thread has exited or qualifiers differ [P] [mma] | all threads of a **warpgroup**: 4 contiguous warps, warp-rank of the first a multiple of 4 (128 threads) [P] [wg]; `.aligned` over the warpgroup, `.sync` only waits for the warp [P] [wgmma] | **one thread** issues the whole operation ("single thread semantics") [P] [tmma],[gran]. Reading the result (`tcgen05.ld`) is a warp-collective instruction, and a warp reaches only its quarter of the lanes: a warpgroup is needed for all of tensor memory [P] [gran],[acc] |
| A | registers (fragment per thread, layout specified per shape) [P] [mma] | registers **or** shared memory via 64-bit descriptor [P] [wfrag] | shared memory via descriptor **or** tensor memory [P] [t10] |
| B | registers [P] | **shared memory only** [P] [wfrag] | **shared memory only** [P] [t10] |
| C/D | registers; D may be C [P] [warp] | registers of the warpgroup, in/out; `scale-d` predicate disables the input [P] [wgmma] | **tensor memory only**; `enable-input-d` predicate disables the input [P] [t10],[tmma] |
| Shared-memory layout | none needed. Optional `ldmatrix`/`stmatrix` load/store 8×8 16-bit tiles shared↔registers [P] [ldm] | descriptor: start address, leading and stride byte offsets (÷16), base offset, swizzle mode none/128B/64B/32B; start aligned to 16 bytes; "swizzle atoms" define the layout [P] [wdesc],[wsmem] | same idea, different bit layout; swizzle none/128B/128B-32B-atomic/64B/32B; plus a 32-bit *instruction descriptor* with exact types, M, N, sparsity [P] [sdesc],[tmma] |
| Synchronous? | yes [P] [mma] | no. `wgmma.fence` before the first MMA and around register accesses; `fence.proxy.async` after writing the shared-memory operands; `wgmma.commit_group`; `wgmma.wait_group N` before A or D registers are accessed [P] [wintro],[fence],[commit],[wait] | no. `tcgen05.commit` makes an **mbarrier** track the MMAs issued by this thread; wait on the mbarrier; `tcgen05.fence::{before,after}_thread_sync` to order across threads; `tcgen05.ld`/`st` are asynchronous too, completed with `tcgen05.wait::{ld,st}` [P] [tsync],[tcommit],[twait] |
| Allocation | none | none by instruction; B (and A) need shared memory | tensor memory: `tcgen05.alloc` by a single warp of the CTA, in units of 32 columns, power of 2 up to 512; address is written to shared memory; it blocks until memory is available; **must be deallocated before the kernel exits**; an mbarrier (8 bytes of shared memory) [P] [talloc],[tmem] |
| Minimum | PTX 6.4 / sm_70 (`m8n8k4`); `wmma` PTX 6.0 / sm_70 [P] [mma],[wmma] | PTX 8.0, **sm_90a** [P] [wgmma] | PTX 8.6, **sm_100a** (also sm_110a); from PTX 8.8 family targets sm_100f, sm_110f; `.kind::i8` only on a-targets [P] [tmma] |
| LLVM NVPTX | intrinsics `llvm.nvvm.mma.*`, `wmma.*`, `ldmatrix`, `stmatrix` [P] [td] (used by `ext/CUDACoreExt.jl`) | intrinsics only for `wgmma.fence/commit_group/wait_group`; **none found for `wgmma.mma_async`** in LLVM main [P] [td],[llvmdoc] | intrinsics for the whole family incl. `tcgen05.mma`, `alloc`, `dealloc`, `commit`, `ld`, `st`, `wait`, `fence`, `cp`, `shift` in LLVM main [P] [td],[llvmdoc]. In which LLVM release they first shipped: not found |

CUTLASS issues all `wgmma` and `tcgen05` instructions as inline PTX (`asm volatile`) [P] [gmma],[umma],[tmemalloc].
Julia's bundled LLVM predates these intrinsics on the Julia versions in use [R], so a Julia
backend would use inline assembly through `llvmcall` too [I]. NVPTX accepts inline asm [P] [llvmdoc]
(visible as `// inline asm` in its documented output); whether it handles the multi-register
in/out operands these instructions need from Julia is not verified.

### 1.2 Shapes and element types

| | `mma.sync` [P] [shape],[mma] | `wgmma.mma_async` [P] [wshape],[wtypes] | `tcgen05.mma`, one CTA, dense, not `.ws` [P] [tshape] |
|---|---|---|---|
| f16 → f16/f32 | m8n8k4 (sm_70), m16n8k8 (sm_75), m16n8k16 (sm_80) | m64 n{8,16,…,256} k16 | M ∈ {64,128}, N = 8…256 step 8, K = 16 |
| bf16 → f32 | m16n8k8, m16n8k16 (sm_80) | same shapes as f16 | same as f16 (`kind::f16`) |
| tf32 → f32 | m16n8k4, m16n8k8 (sm_80) | m64 nN k8 | M ∈ {64,128}, N step 8, K = 8 |
| s8/u8 → s32 | m8n8k16 (sm_75), m16n8k16, m16n8k32 (sm_80) | m64 nN k32, N ∈ {8,16,24,32,48,…} | M ∈ {64,128}, K = 32, a-targets only |
| fp8 (e4m3/e5m2) | m16n8k32 (sm_89) | m64 nN k32 | `kind::f8f6f4`, K = 32; plus 4/6-bit and block-scaled kinds |
| f64 → f64 | m8n8k4 (sm_80); m16n8k{4,8,16} (sm_90) | **none** | **none** |
| other | u4/s4, b1; sparse A; a warp executing m8n8k4 computes 4 MMAs | b1; sparse A | sparse A; `.ws` variants with M=32; two-CTA variants (`cta_group::2`) with M ∈ {128,256} |

`wmma.mma` (sm_70+): m16n16k16, m8n32k16, m32n8k16 for f16/bf16/u8/s8, m16n16k8 tf32, m8n8k4
f64; fragments are "unspecified", filled by `wmma.load` from memory and written by
`wmma.store` [P] [warp],[wmma].

Consequence [I]: Float64 has no warpgroup or tcgen05 instruction, so a backend needs the
`mma.sync` path on Hopper and Blackwell anyway.

### 1.3 Which older instructions newer targets accept

- **`mma.sync` on sm_90 and sm_100: yes, per documentation.** "Requires sm_70 or higher" [P] [mma],
  and the `.target` section states the onion model: "each generation adds new features and
  retains all features of previous generations" [P] [target]. Its speed there relative to the
  native instruction: not found.
- **`wgmma` on sm_100: no, per documentation.** All four `wgmma` instructions say "Requires
  sm_90a" [P] [wgmma],[fence]; a-targets "do not follow the onion layer model … PTX code
  generated for such targets cannot be run on later generation devices" [P] [target].
- **Plain `sm_90` / `sm_100` targets do not accept `wgmma` / `tcgen05`** [I from the target
  notes, which list only a- and f-targets] [P] [wgmma],[tmma]. A backend must emit
  `.target sm_90a` / `sm_100a` (or `sm_100f` with PTX ≥ 8.8). LLVM main defines these
  processors [P] [nvptxtd]; whether GPUCompiler/CUDA.jl can select them: not checked.
- sm_120 (Blackwell GeForce) is not in the `tcgen05` target lists [P] [tmma]; CUTLASS documents
  `mma.sync` kinds for SM120 [P] [bw]. So "generation" is not the model year: it is which of the
  three instruction families the device's target has.

### 1.4 Details that shape the design

Hopper:
- `wgmma.wait_group`: "Accessing the accumulator register or the input register containing the
  fragments of matrix A … without first performing a `wgmma.wait_group` … is undefined
  behavior" [P] [wait]. Accumulator accesses across consecutive `mma_async` of the same shape
  need no fence [P] [fence].
- The descriptor "must be same across all the warps in the warpgroup" [P] [wgmma].
- CUTLASS pattern per k-tile: `warpgroup_fence_operand(accum); warpgroup_arrive();` (=
  `wgmma.fence`) `gemm(...)` (several `mma_async`) `warpgroup_commit_batch(); warpgroup_wait<N>();
  warpgroup_fence_operand(accum)` [P] [sm90coll],[hoptut]. `warpgroup_fence_operand` is an empty
  asm with the register as in/out operand, to keep the compiler from moving the accumulator
  while the hardware writes it [P] [gmma].

Blackwell:
- Tensor memory: "512 columns and 128 rows [lanes] per CTA, with each cell being 32-bits";
  addresses are (lane, column) [P] [tmem]. Warp *w* of a warpgroup accesses lanes 32w…32w+31
  with `ld`/`st` [P] [acc]. With M = 64 the data path still spans all four warps, half used
  (layout F) [P] [dpath]: reading D needs four warps for M = 64 as well [I].
- "The Tensor Memory must be allocated by a single warp in a CTA"; "the number of columns
  allocated must not increase between any two allocations"; `relinquish_alloc_permit` gives up
  the right to allocate [P] [tmem],[talloc].
- `alloc`, `dealloc`, `commit`, `fence`, `wait` are synchronous; `mma`, `cp`, `shift`, `ld`, `st`
  are asynchronous. Consecutive `mma` from the same warp on the same accumulator address and
  shape are "pipelined" (ordered) without waiting. "Instructions issued by different warps are
  always non-pipelined" [P] [tsync].
- Canonical pattern for issue in one thread, read in others: `tcgen05.mma`, `tcgen05.commit
  [mbar]`; consumer: `mbarrier.try_wait` loop, `tcgen05.fence::after_thread_sync`,
  `tcgen05.ld` [P] [tsync].
- Shared-memory reads by `mma`/`cp` go through the async proxy; "the source memory of an A or B
  matrix must not be modified while the MMA instruction using those matrices has not
  completed"; `fence.proxy.async` synchronises generic-proxy writes with it [P] [t10],[tsync].
- `tcgen05.cp` copies shared memory → tensor memory (for A in tensor memory); `tcgen05.shift`
  shifts rows down (convolutions) [P] [tcp]. Not needed for a plain product [I].
- `mbarrier`: an opaque 64-bit object in shared memory, `init`/`arrive`/`try_wait`;
  `try_wait` requires sm_90 [P] [mbar].
- NVIDIA's simplest Blackwell kernel (CuTe tutorial 01) uses **one CTA of 128 threads, no TMA,
  no specialised warps**: all 128 threads copy A and B tiles to shared memory,
  `__syncthreads()`, one warp issues the MMAs and `tcgen05.commit`, everyone waits on the
  mbarrier, then all threads `tcgen05.ld` their part and store; warp 0 allocates tensor memory
  at the start and frees it at the end [P] [bwtut]. The production kernel uses five warp roles
  (MMA, scheduler, mainloop load, epilogue load, epilogue), one warp each for the first four,
  and TMA [P] [sm100k].
- CUTLASS: "These instructions are 2x to 4x faster then Hopper Architecture's WGMMA
  instructions" [P] [bw] (per instruction kind; no claim about whole kernels).

TMA (`cp.async.bulk.tensor`): PTX 8.0, sm_90 or higher, global ↔ shared through a tensor-map,
completion through an mbarrier [P] [tma]. The tensor-map is created on the host [R].

## 2. The existing code

Read: `src/mxu.jl`, `src/mxu_blocks.jl`, `ext/CUDACoreExt.jl`, `src/backend_launch.jl`,
`src/macros.jl` (the `check_mxu` calls), both examples, `lib/KernelInterface/src/device.jl`.

- **Kernel author**: creates `cfg = mxu_config(backend, TA, TC)` on the host and passes it as a
  kernel argument. In the kernel, in top-level `@uniform` statements: `for (i, j) in
  mxu_blocks(cfg, C)`; `c = mxu_fill(cfg, 0)`; per k-step `c = mxu_muladd(cfg, mxu_load_a(cfg,
  A, i, k), mxu_load_b(cfg, B, k, j), c)`; `mxu_store!(cfg, C, i, j, mxu_sync(cfg, c))`. Blocks
  are opaque values. Elements beyond a matrix are zeros and are not stored.
- **MXU** = `Width` consecutive work-items (the sub-group width, 32). A kernel that takes an
  `MXUConfig` is launched on a 1-D grid in whole MXUs (padded, with a warning); `mxu_blocks`
  gives every MXU of a workgroup equally many blocks so they stay in step.
- **Backend** implements `mxu_shapes(backend, TA, TC)` and, per shape, the five functions for
  `MXUConfig{M,N,K,TA,TC,Width,Backend}`, reading and writing elements with `mxu_get` /
  `mxu_set!`. The CUDA extension does this with `llvm.nvvm.mma.*` intrinsics: every thread
  loads its own fragment elements straight from the matrix into registers. No shared memory,
  no barrier.
- **Shared code** supplies a software implementation (`Instruction = Nothing`), blocks made of
  several instructions (`PartMXU`, sharing loaded operands), and helpers to pass blocks through
  `@localmem` (`mxu_copyto!`, `mxu_localmem`).
- `mxu_sync` exists for asynchronous units and does nothing today.
- Device interface available to a backend: `localmemory(T, Val(dims))` (static size, one per
  call site), `barrier()` over the workgroup, `sub_group_barrier()` over a sub-group. There is
  no barrier for a set of sub-groups, and no dynamically sized local memory.

## 3. Proposal

### 3.1 What the kernel author writes

```julia
@kernel function matmul!(C, @Const(A), @Const(B), cfg)
    @uniform for (i, j) in mxu_blocks(cfg, C)        # the blocks of C of this MXU
        mxu_muladd!(cfg, C, A, B, i, j)              # block of C += rows of A * columns of B
    end
end

cfg = mxu_config(backend, eltype(A), eltype(C))      # host, unchanged
M, N, _ = mxu_shape(cfg)
matmul!(backend)(C, A, B, cfg; ndrange = cld(size(C,1), M) * cld(size(C,2), N) * mxu_width(cfg))
```

Contract of the call (the existing rules, nothing new): executed by all work-items of an MXU,
in a top-level `@uniform` statement of a kernel that takes `cfg`; `A`, `B`, `C` are any
matrices on the device; what is beyond a matrix is zero and is not stored; a sub-range of K is
a `view`. One addition: all MXUs of a workgroup reach the call together, as they already must
reach a `@synchronize` (and as `mxu_blocks` already guarantees).

The user's kernel names no warp, register, shared memory, descriptor, tensor memory, barrier
or wait. `mxu_width(cfg)` is 32 or 128 depending on the device, but the user only ever writes
it symbolically.

### 3.2 Shared code (all of it)

```julia
# generic: from the five functions of a register unit; this is today's example kernel body
@inline function mxu_muladd!(cfg::MXUConfig, C, A, B, i, j)
    c = mxu_fill(cfg, 0)
    for k in 1:mxu_shape(cfg)[3]:size(A, 2)
        c = mxu_muladd(cfg, mxu_load_a(cfg, A, i, k), mxu_load_b(cfg, B, k, j), c)
    end
    mxu_store!(cfg, MXUAdd(C), i, j, c)   # a wrapper whose `mxu_set!` adds: backends unchanged
end
```

plus: `mxu_muladd!` in `MXU_FUNCTIONS`; the MXU width asked from the backend instead of always
the sub-group width (one overridable function, default as today); remove `mxu_sync`. The
software path, AMD's WMMA and `mma.sync` on every NVIDIA generation work through the generic
method with no backend change. The five functions remain public as the lower level for
register units; the documentation says that only `mxu_muladd!` reaches every device's native
instruction.

### 3.3 What each backend does behind `mxu_muladd!`

| Step | Ada and earlier, and the fallback everywhere (`mma.sync`) | Hopper (`wgmma`, MXU = warpgroup, Width 128) | Blackwell (`tcgen05`, MXU = warpgroup, Width 128) |
|---|---|---|---|
| start | accumulator registers = 0 | accumulator registers = 0 | first warp of the workgroup: `tcgen05.alloc` (columns for all MXUs of the workgroup), `mbarrier.init`; `barrier()` |
| per k-tile: operands | each thread loads its fragment of A and B from the matrices into registers | all 128 threads copy the A and B tiles into the MXU's slot of a backend-owned `localmemory`; `barrier()`; `fence.proxy.async` | same copy; `barrier()`; `fence.proxy.async` |
| per k-tile: multiply | `mma.sync` | one asm block in all threads: `wgmma.fence`; `wgmma.mma_async` × (tile K ÷ instruction K) with descriptors; `wgmma.commit_group`; `wgmma.wait_group 0` | one thread of the MXU: `tcgen05.mma` × n (first with `enable-input-d` false), `tcgen05.commit [mbar]`, `mbarrier.try_wait` loop, `tcgen05.fence::before_thread_sync`; then `barrier()` |
| end | each thread adds its accumulator elements into C | each thread adds its accumulator elements into C (fragment layout of the ISA) | all four warps: `tcgen05.fence::after_thread_sync`, `tcgen05.ld`, `tcgen05.wait::ld`, add into C; `barrier()`; first warp: `tcgen05.dealloc` |
| code | exists (`ext/CUDACoreExt.jl`), unchanged | new method in the extension; inline PTX | new method in the extension; inline PTX |

The Blackwell column is the structure of NVIDIA's tutorial kernel [P] [bwtut] with the
tensor-memory lifetime moved inside the call; the Hopper column is the CuTe Hopper tutorial
loop [P] [hoptut] with plain copies and `wait_group 0`.

Waiting inside the same call that issued the multiply (Hopper: inside the same asm block) is
deliberate: on return every value the compiler sees is an ordinary value again, so no
asynchronous state crosses a Julia-visible boundary and no `warpgroup_fence_operand`
equivalent is needed [I].

### 3.4 Ownership

| Resource | Owner | Lifetime |
|---|---|---|
| operand staging in shared memory | backend method, `KI.localmemory` sized for the largest number of MXUs a workgroup can have (1024 ÷ 128 = 8), indexed by the MXU's number in the workgroup | static; contents valid from the barrier after the copy until the wait after the multiply |
| descriptors, swizzle mode, instruction descriptor | backend method; compile-time constants from `cfg` plus the slot address | one k-tile |
| tensor memory, mbarrier (Blackwell) | backend method; allocated and freed by the first warp of the workgroup | one `mxu_muladd!` call (later: one kernel, see 3.5) |
| barriers | `KI.barrier()` of the workgroup, called inside the backend method | - |
| waiting (commit/wait, mbarrier) | backend method | inside the call |
| which MXU computes which block; padding of the launch | shared code, as today (`mxu_blocks`, `mxu_launch`) | - |

Any number of work-items per workgroup stays possible: the launch already pads to whole MXUs,
now of 128. The one hard limit is Blackwell's 512 tensor-memory columns per CTA: (accumulator
columns per MXU) × (MXUs per workgroup) ≤ 512. With N ≤ 64 and 32-bit accumulators the largest
possible workgroup (8 MXUs) fits [I]; `mxu_shapes` should offer only such N by default, and the
launch checks the product for user-chosen shapes.

### 3.5 Performance given up, and how it comes back without changing user kernels

| NVIDIA's design | Given up initially | Recoverable inside the backend? |
|---|---|---|
| asynchronous overlap of load and multiply (`wait_group N>0`, several staging stages) | yes: each k-tile is copy → barrier → multiply → wait | yes: the method owns the whole K loop; more staging slots and a deferred wait are internal |
| TMA (`cp.async.bulk.tensor`) instead of per-thread copies | yes | yes, for arguments that are plain dense device arrays: the method specialises on the array type, and the launch (which already inspects the arguments for `cfg`) creates the tensor-map. Lazy/wrapped matrices keep the copy path |
| swizzled shared-memory layouts | yes: start with the simplest layout the descriptor accepts (no swizzle) | yes: layout is private to the method |
| dedicated producer / consumer / epilogue warps | yes: every work-item of the MXU copies, then waits | yes: roles are assigned by lane inside the method; if an MXU needs more warps (e.g. a producer warpgroup beside a consumer warpgroup) only `mxu_width(cfg)` changes, which users write symbolically |
| tensor memory allocated once per CTA, persistent tile scheduler | per call | once per kernel needs a prologue/epilogue around the kernel body, which `@kernel` can add since it already detects MXU calls; invisible to users |
| two-CTA MMAs (`cta_group::2`), clusters | not used | only with cluster launches in KernelAbstractions; out of scope |
| operand reuse across blocks (`collector` qualifiers, shared A across several N-blocks) | not used | partly: choose a larger native N; otherwise no |

With the five-function shape none of the first four rows is recoverable, because load and
multiply are separate user-visible steps with value semantics.

### 3.6 The alternative considered

Keep the accumulator visible and fuse only the loads:

```julia
c = mxu_fill(cfg, 0)
for k in 1:K:size(A, 2)
    c = mxu_muladd(cfg, A, (i, k), B, (k, j), c)
end
mxu_store!(cfg, C, i, j, c)
```

It fixes the operand problem (B can never be a register value on Hopper/Blackwell) and keeps
custom initial values, several products into one accumulator, and other destinations. But on
Blackwell `c` is a slot of tensor memory: copying `c` aliases it, it must be stored exactly
once, something must allocate it before the first `mxu_fill` and free it on every path out of
the kernel, and the number of live accumulators must be known to size the allocation. Those
are hidden rules of the kind the owner's criterion rejects, and the backend still cannot
pipeline across k-steps. Its extra expressiveness is available today through the five
functions on register units. I recommend the one call; this variant could be added later as a
second level if a real kernel needs it.

Keeping the five functions unchanged as the only interface is not viable for native Hopper or
Blackwell instructions for the reason in the summary; it remains fully viable for `mma.sync`
on all three.

## 4. Open questions that only hardware (or the toolchain) can answer

1. `mma.sync` on H100 and B200: does the existing extension run unchanged, and how far is it
   from the native instruction? This decides how urgent the native paths are.
2. Toolchain: can GPUCompiler/CUDA.jl emit `.target sm_90a` / `sm_100a` with PTX ≥ 8.0 / 8.6,
   and does Julia's LLVM (per Julia version) pass inline PTX with many in/out registers
   through unchanged? Which CUDA toolkit's `ptxas` is required?
3. Hopper: are the accumulator values correct when each k-tile is its own asm block ending in
   `wait_group 0`, i.e. does the compiler never need more than that?
4. Blackwell: cost of `tcgen05.alloc`/`dealloc` per call; `alloc` blocks when memory is not
   available [P] [talloc] - with several CTAs resident on an SM, does this serialise them?
5. Blackwell: several warpgroups of one CTA each issuing `tcgen05.mma` into different columns
   and each reading its result with `tcgen05.ld`: the ISA does not forbid it, CUTLASS never
   does it (one MMA warp per CTA). If it does not work, MXUs per workgroup is 1 on Blackwell
   and larger workgroups only add idle or copying work-items.
6. Is `fence.proxy.async` required after plain stores plus a barrier (the ISA says so; the
   CuTe tutorial shows only `__syncthreads()`; whether its copy helper adds the fence was not
   checked)?
7. Does the unswizzled layout work for all element types, and what does it cost?
8. A kernel that throws (KernelAbstractions kernels can) exits with tensor memory allocated,
   which the ISA forbids. What happens, and is a trap acceptable?
9. Shared-memory budget: staging for 8 MXUs statically versus the 48 KB default limit, for the
   larger element types and shapes.
10. Whether the workgroup `barrier()` is enough in practice or a per-MXU barrier (named
    `bar.sync id, 128` or an mbarrier) is worth the extra glue.

Uncertain in this document itself: the LLVM release in which each intrinsic shipped; the Julia
↔ LLVM version mapping [R]; host-side tensor-map creation [R]; the PTX ISA version number of
the fetched page (9.4 or 9.5).

## Sources

All fetched 2026-12-07. The keys are the bracketed labels used above.

- [PTX] - PTX ISA, whole document
- [warp] - PTX 9.7.16 warp-level MMA, introduction
- [shape] - PTX 9.7.16.1 matrix shapes (`wmma`, `mma`)
- [wmma] - PTX `wmma.mma`
- [mma] - PTX `mma`
- [ldm] - PTX `ldmatrix` (`stmatrix` follows it)
- [wintro] - PTX 9.7.17 warpgroup MMA, introduction
- [wg] - PTX warpgroup definition
- [wshape] - PTX `wgmma` shapes
- [wtypes] - PTX `wgmma` data types
- [wfrag] - PTX `wgmma` register fragments and where A and B may be
- [wsmem] - PTX `wgmma` shared-memory layout, swizzling
- [wdesc] - PTX `wgmma` matrix descriptor
- [wgmma] - PTX `wgmma.mma_async`
- [fence] - PTX `wgmma.fence`
- [commit] - PTX `wgmma.commit_group`
- [wait] - PTX `wgmma.wait_group`
- [tmem] - PTX tensor memory, addressing, allocation
- [tshape] - PTX `tcgen05` matrix shapes (data-movement shapes follow)
- [sdesc] - PTX `tcgen05` shared-memory descriptor (instruction descriptor follows)
- [gran] - PTX `tcgen05` issue granularity
- [tsync] - PTX `tcgen05` memory consistency model, canonical patterns, shared-memory accesses
- [talloc] - PTX `tcgen05.alloc`, `dealloc`, `relinquish_alloc_permit`
- [acc] - PTX `tcgen05.ld`/`st` access restrictions
- [twait] - PTX `tcgen05.wait` (`ld`, `st` precede it)
- [tcp] - PTX `tcgen05.cp` (`shift` follows it)
- [t10] - PTX 9.7.18.10 `tcgen05` MMA operations: where A, B, D reside
- [dpath] - PTX `tcgen05` data-path layouts
- [tmma] - PTX `tcgen05.mma`
- [tcommit] - PTX `tcgen05.fence`; `tcgen05.commit` is the next section (9.7.18.12.1)
- [mbar] - PTX `mbarrier`
- [tma] - PTX `cp.async.bulk.tensor`
- [target] - PTX `.target` directive: onion model, a- and f-targets (section anchor not determined; search the page for "onion layer model")
- [td] - LLVM `IntrinsicsNVVM.td`
- [llvmdoc] - LLVM `NVPTXUsage.md`
- [nvptxtd] - LLVM `NVPTX.td` (processors)
- [gmma] - CuTe `mma_sm90_gmma.hpp`
- [umma] - CuTe `mma_sm100_umma.hpp`
- [tmemalloc] - CuTe `tmem_allocator_sm100.hpp` (also read: `cute/arch/copy_sm100.hpp`, `cutlass/arch/barrier.h` where `umma_arrive` is `tcgen05.commit`)
- [hoptut] - CuTe tutorial `hopper/wgmma_sm90.cu`
- [bwtut] - CuTe tutorial `blackwell/01_mma_sm100.cu`
- [sm90coll] - CUTLASS `sm90_mma_tma_gmma_ss_warpspecialized.hpp` (also read: `kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp`, producer and two consumer warpgroups)
- [sm100k] - CUTLASS `sm100_gemm_tma_warpspecialized.hpp` (also read: `collective/sm100_mma_warpspecialized.hpp`)
- [bw] - CUTLASS `blackwell_functionality.md`

[PTX]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
[warp]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions
[shape]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-shape
[wmma]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-wmma-mma
[mma]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma
[ldm]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-ldmatrix
[wintro]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions
[wg]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-warpgroup
[wshape]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-shape
[wtypes]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-data-types
[wfrag]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-fragment
[wsmem]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-shared-memory-layout
[wdesc]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-shared-memory-layout-matrix-descriptor
[wgmma]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-mma
[fence]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-fence
[commit]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-commit-group
[wait]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-wait-group
[tmem]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-memory
[tshape]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-matrix-shape
[sdesc]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-shared-memory-descriptor
[gran]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-issue-granularity
[tsync]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model
[talloc]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-alloc-dealloc-relinquish-alloc-permit
[acc]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-tensor-memory-ld-st-access-restrictions
[twait]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-wait
[tcp]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-cp
[t10]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma
[dpath]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-data-path-layout-organization
[tmma]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma
[tcommit]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-special-sync-operations-fence
[mbar]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier
[tma]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor
[target]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
[td]: https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/IR/IntrinsicsNVVM.td
[llvmdoc]: https://github.com/llvm/llvm-project/blob/main/llvm/docs/NVPTXUsage.md
[nvptxtd]: https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/NVPTX/NVPTX.td
[gmma]: https://github.com/NVIDIA/cutlass/blob/main/include/cute/arch/mma_sm90_gmma.hpp
[umma]: https://github.com/NVIDIA/cutlass/blob/main/include/cute/arch/mma_sm100_umma.hpp
[tmemalloc]: https://github.com/NVIDIA/cutlass/blob/main/include/cute/arch/tmem_allocator_sm100.hpp
[hoptut]: https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/hopper/wgmma_sm90.cu
[bwtut]: https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/blackwell/01_mma_sm100.cu
[sm90coll]: https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp
[sm100k]: https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized.hpp
[bw]: https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/blackwell_functionality.md

<!-- END proposal_nvidia_mxu_abstraction.md -->

