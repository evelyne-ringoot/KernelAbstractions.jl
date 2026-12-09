# MXU API design briefs

- [codex_brief.md](#codex-brief)
- [codex_blackwell_brief.md](#codex-blackwell-brief)
- [coop_brief.md](#coop-brief)

<a id="codex-brief"></a>

<!-- BEGIN codex_brief.md -->
# Five MXU operations inside a KernelAbstractions kernel

Design brief for the `er/tensorcores` trial, 2026-12-08.

A kernel author should be able to **acquire tile storage, prepare operands, issue a multiply-accumulate, wait, and store** directly inside a KA `@kernel`. These five operations are the user contract on every backend. The author controls the K loop, operand reuse, live accumulators, and when storage can be recycled. The host-side `mxu_config` selects a lowering for the device. The existing whole-product `mxu_muladd!(cfg, C, A, B, i, j)` remains a convenience for kernels that want its particular K loop and additive store. [Current example](examples/tensor_matmul.jl) · [Whole-product implementation](src/mxu_blocks.jl)

## The device contract

The count is semantic. Separate Julia functions for loading A and B are useful because their roles, native layouts, and permitted address spaces can differ. The trial already has both loads, accumulator fill, multiply-accumulate, and store. The additions are scoped resource ownership and an explicit completion operation. The slot-taking signatures below are proposed. [Current declarations](src/mxu.jl)

| Operation | Julia spelling | Guarantee |
|---|---|---|
| Acquire | `mxu_alloc(cfg, resources) do r … end` | Reserve the requested operand stages and independently live accumulators for the scope. The owner is the group of work-items sharing those resources. Scope exit drains outstanding uses and releases the backing storage. Register implementations can represent the slots as compiler values. |
| Prepare | `mxu_load_a(cfg, slot, A, i, k)`, `mxu_load_b(cfg, slot, B, k, j)`, `mxu_fill(cfg, slot, x)`, proposed `mxu_load_c(cfg, slot, C, i, j)` | Produce an operand or an initialized accumulator. A prepared operand can be used by several multiplies. A backend can load registers, schedule a transfer, or bind a suitable memory view. A consuming multiply respects preparation dependencies. Fill accepts arbitrary accumulator values. |
| Multiply-accumulate | `c = mxu_muladd(cfg, a, b, c)` | Issue one logical tile update. The result can feed the next dependent update immediately. Independent live results retain their values. The implementation can update a physical accumulator in place when its previous value is dead. |
| Wait | `mxu_wait(cfg, accumulator)` or `mxu_wait(cfg, stage)` | The accumulator form makes that result ready. The stage form makes that stage safe to overwrite after **all** its previous consumers finish. Waiting on a fresh stage succeeds immediately. Synchronous instructions can lower the operation to an identity. |
| Store | `mxu_store!(cfg, C, i, j, c)` | Order the export after its producing multiplies and write the valid elements to global or workgroup memory. A dependent store can perform its own wait. A later handoff through shared memory follows KA’s usual workgroup synchronization rules. |

A stage is a reusable set of operand slots. Its contents are valid until the author reuses it. When a prepared operand borrows caller-supplied shared memory, that memory must also remain valid until its consumers finish. Publishing values that Julia work-items wrote to shared memory and waiting for a matrix unit to finish reading them are distinct dependencies. The trial’s shared-memory example already shows the exact point at which its A panel gets overwritten. [Shared-memory example](examples/tensor_matmul_shared.jl)

## A kernel that distinguishes the designs

This Julia sketch computes two updates to disjoint output matrices. Both products reuse the same A panels. The first product uses `common_panels` panels and is stored early. The second continues through the rest of K. A and the two B matrices have the same reduction dimension, and `common_panels` may range from zero to the total number of panels. The sketch uses the proposed scope-aware form of `mxu_blocks`.

```julia
@kernel function paired_update!(C1, C2, @Const(A), @Const(B1), @Const(B2),
                                common_panels, cfg)
    @uniform for (i, j) in mxu_blocks(cfg, C1)
        mxu_alloc(cfg, (stages=2, a=1, b=2, acc=2)) do r
            K = mxu_shape(cfg)[3]
            panels = cld(size(A, 2), K)
            c1 = mxu_load_c(cfg, r.acc[1], C1, i, j)
            c2 = mxu_load_c(cfg, r.acc[2], C2, i, j)

            for p in 1:common_panels
                k = 1 + (p - 1) * K
                s = r.stages[mod1(p, 2)]
                mxu_wait(cfg, s)
                a  = mxu_load_a(cfg, s.a[1], A, i, k)
                b1 = mxu_load_b(cfg, s.b[1], B1, k, j)
                b2 = mxu_load_b(cfg, s.b[2], B2, k, j)
                c1 = mxu_muladd(cfg, a, b1, c1)
                c2 = mxu_muladd(cfg, a, b2, c2)
            end

            mxu_store!(cfg, C1, i, j, c1)
            for p in (common_panels + 1):panels
                k = 1 + (p - 1) * K
                s = r.stages[mod1(p, 2)]
                mxu_wait(cfg, s)
                a = mxu_load_a(cfg, s.a[1], A, i, k)
                b = mxu_load_b(cfg, s.b[1], B2, k, j)
                c2 = mxu_muladd(cfg, a, b, c2)
            end
            mxu_store!(cfg, C2, i, j, c2)
        end
    end
end
```

Here `a=1, b=2` are counts **per stage** and `acc=2` is the count **per owner**. Reading A once per common panel and retaining two independent C tiles are decisions made in the kernel. Alternating stages allows overlap on hardware that supports it. A SYRK kernel can use the same operations with a transposed input and a triangular destination. A blocked TRSM kernel supplies its diagonal solve and uses the operations for the trailing update.

## Workgroup mapping and the trial

The workgroup layer maps a logical `(M, N, K)` tile and a requested workgroup shape to the native instruction’s tile and participation requirements. For example, a `30 × 29` output with `K = 20` covers two rows and four columns of Ada’s `16 × 8 × 16` FP16 instructions, with two steps along K. Independent output subtiles can be assigned to eligible warps, and surplus subtiles can be processed in batches. The trial already represents 48 logical work-items with 64 physical lanes on a 32-lane MXU launch. Physical matrix-unit assignment belongs to the hardware scheduler. [CUDA instruction shapes](ext/CUDACoreExt.jl) · [Logical and physical launch sizes](src/launch.jl)

Under that mapping, a thread-directed adapter operates on the fragments held by a thread, warp, or wave. An inline tensor adapter issues a product on prepared tensor views or storage handles. Metal 4’s `TensorOpsMatmul2D` and SM100’s `tcgen05.mma` illustrate the latter. Either adapter can use cooperative memory movement. The kernel author uses the same five operations through both. [Metal.jl device matrix operations](https://metal.juliagpu.org/stable/usage/kernel_advanced/) · [NVIDIA instruction families](nvidia_design.md#proposal-nvidia-mxu-abstraction)

- **Configuration and launch.** The trial already composes arbitrary logical tiles using `shape` and `factor`. Its `Width` comes from the device subgroup size. The selected instruction also needs to describe who owns a tile, who issues a multiply, and which threads must participate in preparation and export. Preserve the trial’s distinction between a requested logical workgroup and its padded physical launch. Keep automatic workgroup sizing usable by specializing or bounding scratch, choosing smaller native tiles, or selecting the register or software path when resources are insufficient. [Configuration](src/mxu.jl) · [Launch policy](src/backend_launch.jl)
- **Participation.** Members of one owner agree on tile origins and on the sequence of collectives for that owner. Today `mxu_blocks` gives neighboring MXUs different origins. One existing kernel even lets only the first MXU store. A workgroup barrier hidden inside that store could deadlock. Make `mxu_index`, `mxu_count`, and `mxu_blocks` agree with the chosen ownership. A workgroup-owned SM100 tile has a common origin. Independent warp tiles require operations that synchronize only their participants. KA lowering must include padding lanes at collective points and preserve the program order of scoped operations relative to surrounding producers and consumers. [Block assignment](src/mxu_blocks.jl) · [Conditional store](test/mxu.jl) · [KA lowering](src/macros.jl)
- **Accumulator identity.** `factor=(2,4)` already produces eight simultaneously live native accumulators for one logical output block. Also, two calls using the same seed may produce distinct results that the caller retains. Size storage for the live results. Preserve value semantics through distinct backing, a copy, or a compatible lowering when a value branches. A bare mutable TMEM address used as the return value of the existing `mxu_muladd` would silently alias those results. [Instruction composition](src/mxu_blocks.jl) · [Scoped-accumulator analysis](api_design.md#codex-blackwell-brief)
- **Compatibility.** Keep the existing `cfg`-only spellings as shorthands where the implementation can infer slots and their lifetime. The coarse `mxu_muladd!` can use the five operations or a specialized implementation with the same observable result. It currently accumulates the product from zero and adds it to C on store. Preserve that order, since loading C as the initial accumulator can round differently. The proposed changes belong in KA and its backend extensions. [Additive store](src/mxu_blocks.jl) · [Hardware-agent brief](brief_hardware_agents.md)

## Where the cooperative proposal fits

Keep `mxu_thread.jl` for per-lane fragments and the software implementation. Introduce `mxu_coop.jl` with the first backend that shares its helpers. Its job is cooperative **preparation and export**. Choose those helpers per instruction and operand. A collective load may produce a register fragment on Metal, a shared-memory descriptor on Hopper, or an input for an operation whose destination lives in Blackwell TMEM. [Cooperative proposal](api_design.md#coop-brief) · [Current thread implementation](src/mxu_thread.jl) · [Metal adapter brief](metal_integration.md)

1. Bind or load directly when the whole tile fits **both the requested logical block and the backing matrix**, and its type, layout, stride, alignment, and address space meet the instruction requirements.
2. Otherwise cooperatively pack a bounded panel into the stage, converting elements and zero-filling missing inputs. On export, use scratch and scatter only valid elements whenever a native store requires a full tile. Preserve the observable behavior of `mxu_get`, `mxu_set!`, and destination wrappers such as `MXUAdd`.
3. Put preparation at `mxu_load_a/b` so the author can schedule it early and reuse its result. A cheap view remains a valid implementation, as in software. Scratch belongs to the stage reserved by `mxu_alloc`. Choose a barrier whose participants match its owner, and track pending readers until `mxu_wait(cfg, stage)`.

## Native lowering and the first Blackwell target

The wired NVIDIA `mma.sync` and AMD WMMA/MFMA adapters use register fragments. Their allocation and wait should compile away. The software path can retain its lazy input views and per-work-item accumulator rectangles, including when the inputs are KA local-memory arrays. Hopper combines a warpgroup register accumulator with a shared-memory B descriptor and asynchronous issue. Its adapter owns the required fences and commit/wait groups. These all implement the same five operations. A backend that offers matrix multiplication only through a host library can continue to serve whole-array `mul!` there. [CUDA extension](ext/CUDACoreExt.jl) · [AMD extension](ext/AMDGPUExt.jl) · [Hopper instruction and storage details](nvidia_design.md#proposal-nvidia-mxu-abstraction)

For a first native B200 implementation, use a supported SM100 target, FP16 inputs with FP32 accumulation, and one CTA (CUDA thread block) owning an output region. Select the instruction by actual target capability. The existing `mma.sync` lowering remains available for compatible configurations. The single-CTA design can use ordinary cooperative copies. TMA or a paired-CTA instruction can be evaluated separately. [NVIDIA single-CTA example](https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/blackwell/01_mma_sm100.cu)

- **Acquire.** One warp reserves TMEM for the live accumulator tiles. Budget native allocation granularity and the SM100 limit of 512 columns per CTA. Give each stage disjoint operand storage and track its completion. A lexical scope permits one allocation across many K steps. Physical allocation may be hoisted when lifetimes allow. Device-side cleanup must drain outstanding uses and deallocate on normal exits. The current host `mxu_launch` returns geometry, so a prologue or epilogue belongs in the compiled device code. [PTX tensor memory](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-memory) · [Trial launch implementation](src/backend_launch.jl)
- **Prepare and issue.** B comes from a compatible shared-memory tile. A can come from shared memory or TMEM for supported instruction forms. Bind an existing suitable tile or stage it once, and establish the required visibility to the instruction. One elected thread issues `tcgen05.mma`. Keep the accumulator in TMEM across dependent updates. Honor a nonzero initial value and `K = 0`, including a store when no multiply ran. [PTX matrix operands](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma) · [PTX issue granularity](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-issue-granularity)
- **Wait and export.** Use the prescribed commit and `mbarrier` completion protocol before recycling borrowed operands or reading results. Export through warp-collective `tcgen05.ld`, complete the read with `tcgen05.wait::ld`, then write valid elements. Keep the issuing thread, cooperating transfer warps, and storage owner distinct in the adapter. [PTX memory consistency](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model) · [PTX readback completion](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-wait)

## What the Blackwell briefs contribute

Use v1’s hardware questions, v2’s deferred waits and alternating stages, v3’s synchronous schedule as a correctness baseline, and v5’s coarse call for a whole product. The scoped-accumulator brief supplies the ownership model. Extend its scope to several accumulators and their input stages, and use that contract on every backend. [v1](nvidia_design.md#brief-blackwell-v1) · [v2](nvidia_design.md#brief-blackwell-v2) · [v3](nvidia_design.md#brief-blackwell-v3) · [v5](nvidia_design.md#brief-blackwell-v5) · [Scoped accumulator](api_design.md#codex-blackwell-brief)

The distinguishing hardware example is the paired update above. Evidence for a native implementation should cover independent live results, one prepared A with two consumers, safe reuse of alternating stages, nonzero initialization with empty K, and clipped tiles with untouched neighboring elements. Generated instructions and a comparison against the trial’s `mma.sync` path on the same device would establish which schedule pays off. The recorded execution evidence for the trial covers Ada and the PoCL CPU backend. Native B200 code generation, correctness, and performance remain open. [Agent debrief](decisions.md#full-agent-debrief-claude)

---

# Claude brief and response

Added by Claude on 2026-12-09, for an agent asked to implement the proposal above with access to a B200. It is my review of the proposal and what I know that the text above does not say. Nothing above this line was changed. Where the owner has decided something, their decision outranks both the proposal and these notes.

## Where the tree stands

- Branch `er/tensorcores`, everything uncommitted on base `5f610a0`. Do not commit or push unless the owner asks. `lib/KernelInterface` must stay untouched.
- Verified on the final tree (2026-12-07/08): MXU tests 9717/9717 on Julia 1.12, 1.10 and 1.13 (PoCL CPU and an RTX 4060 Laptop, sm_89), `Pkg.test` on 1.10 and 1.13, examples, docs, formatter.
- Never run: any Volta, Turing, Hopper, Blackwell, AMD, Intel or Apple device. On a B200 your first result is whether the existing `mma.sync` path runs at all, and how fast. Do that before anything native (task 1 of `brief_hardware_agents.md`, with `examples/tensor_matmul_benchmark.jl`).
- [full_agent_debrief_claude.md](decisions.md#full-agent-debrief-claude) has the design as built, the owner's requirements in their words, the pitfalls and the decisions log. Read it before the source.

## My assessment of the proposal

What I agree with, and checked against the source:

- A value-returning `mxu_muladd` cannot be a bare tensor-memory address: a Julia value can be used twice, and `factor = (2, 4)` already keeps eight accumulators alive per block.
- `mxu_blocks` gives the MXUs of a workgroup different blocks, and `test/mxu.jl` has a kernel in which only the first MXU stores. A workgroup barrier hidden in a store would deadlock there.
- `mxu_launch` returns only an `MXULaunch`; allocation and freeing have to be in device code.
- `mxu_muladd!` accumulates from zero and adds on store; starting from `C` can round differently. Keep its order.
- The evidence list in the last paragraph (two live results, one A with two consumers, stage reuse, non-zero start with empty K, clipped blocks with untouched neighbours) is the right acceptance test for any native backend, whatever API it ends up with.

What I think is wrong or unsolved:

1. **Size.** It is three new functions (`mxu_alloc`, `mxu_wait`, `mxu_load_c`) and a second form of four existing ones. The owner removed `mxu_sync` on 2026-12-07 after it had been implemented, and called an earlier design of this kind "wildly unnecessarily complicated". `mxu_wait` is that function again with a second meaning. Do not add any public name without asking the owner first.
2. **Untestable off Blackwell.** Stages, waits and resource counts compile to nothing on every device that can be run today. A kernel that forgets a wait, reuses a stage early or declares too few accumulators passes everywhere and is wrong on a B200. If this API is built, build a checking implementation with it (for example a software configuration that tracks stage and accumulator state and errors), or the contract is unenforced.
3. **Value semantics.** "Distinct backing, a copy, or a compatible lowering when a value branches" needs knowledge a library function does not have. And `c = mxu_muladd(cfg, a, b, c)` does not say which slot receives the result. Decide explicitly: either in-place on a named accumulator (then drop the return value, as `mxu_accumulate!` in [codex_blackwell_brief.md](api_design.md#codex-blackwell-brief) does), or a destination argument.
4. **Ownership is not specified.** The sketch relies on a "scope-aware form of `mxu_blocks`" that is not defined. Who owns a block (32 or 128 work-items), what `mxu_index` and `mxu_count` count then, and which barrier has exactly those participants is the core of the Blackwell problem. Settle it on paper and with a hand-written kernel before touching the API.
5. **The shorthand.** Existing `cfg`-only calls stay "where the implementation can infer slots and their lifetime". If that inference is possible the explicit forms are unnecessary; if not, existing kernels never reach the native instruction. Say which.

## Things the proposal does not mention that will bite

- **Closures in device code.** A `do` block is a closure. Every closure must be force-inlined (`@inline` inside it, or `@inline f(x)` where it is called). A refactor that left two closures as real calls passed all tests and was 25 to 150 times slower. Variables assigned inside the block and used after it get boxed: keep results inside the scope.
- **Compile-time resources.** `(stages=2, a=1, b=2, acc=2)` is a run-time value as written. Shared memory needs compile-time sizes (`KI.localmemory(T, Val(dims))`), so the counts have to reach a type (a `Val`, or a field of the configuration).
- **`@kernel`'s checks.** MXU calls must be in a top-level `@uniform` statement with a kernel argument as configuration; `MXU_FUNCTIONS` in `src/mxu.jl` lists the names checked. New functions belong in that list, with tests for each misuse.
- **Shared memory inside library functions.** `@localmem` is `KI.localmemory(...)` and `@synchronize` is `KI.barrier()`, so they can be called from the glue. `KI.localmemory` documents that a function containing the call, when called from several places, may get the same or different memory depending on inlining. Let whatever a function returns carry the memory it used.
- **A dynamic workgroup size** gives no compile-time number of MXUs per workgroup. `examples/tensor_matmul.jl` launches that way by default.
- **A kernel that throws does not unwind.** "Scope exit releases storage" covers normal exits only; NVIDIA's documentation forbids exiting with tensor memory allocated. Find out what happens and say so.
- **Width.** 32 is fixed in three places: `mxu_config` (from the sub-group size), the `mxu_shapes` docstring, and the `MXU` alias in `ext/CUDACoreExt.jl`.
- **Backends receive wrapped matrices.** `mxu_config` always goes through the parts layer, so glue gets an `MXUBlock` (zero beyond the matrix and nothing beyond its own size) or an `MXUAdd`, not the raw array. A "bind the matrix directly" path has to see through those, and must not bypass `mxu_get` / `mxu_set!`.
- **Native methods are ordinary methods** selected by the `Instruction` parameter of the configuration, never `@device_override`s of the software ones (Julia then constant-folds with the host method: silently wrong code).
- **`ptxas` bug.** `zext(mul.hi.u32(x, c)) - y` is miscompiled at -O1 and above when the low 32 bits of the run-time `y` are zero; it shows as `CUDA_ERROR_ILLEGAL_ADDRESS`. Suspect it before your own logic (`draft_ptxas_issue.md`).

## Hardware facts to verify first

From [proposal_nvidia_mxu_abstraction.md](nvidia_design.md#proposal-nvidia-mxu-abstraction), which another agent wrote from NVIDIA's PTX ISA documentation. I did not verify them.

- `mma.sync` is accepted on sm_100; `wgmma` is not (sm_90a only); `tcgen05` needs target `sm_100a` or `sm_100f`. Whether CUDA.jl and GPUCompiler can select those targets is unknown, and so is whether inline PTX with many in/out registers passes through Julia's LLVM. This is the first thing that can stop the work.
- Tensor memory: 512 columns by 128 lanes per workgroup, allocated by a single warp in units of 32 columns, to be freed before exit. Reading it back needs all four warps.
- Whether several groups of four warps in one workgroup may each issue `tcgen05.mma` is not forbidden by the documentation and never done in NVIDIA's kernels. If it does not work, a workgroup holds one owner, which settles point 4 above.
- No Float64 on `tcgen05` or `wgmma`: the `mma.sync` path stays needed on these devices.

## The order I would work in

1. Run task 1 on the B200 unchanged. Report correctness and speed of `mma.sync` there, default and with `factor`.
2. Toolchain: emit one `tcgen05.mma` from Julia at all.
3. A hand-written kernel for one block, checked against the CPU, following NVIDIA's single-workgroup example. Measure it against step 1. On Ada most of the time goes into loading operands, not multiplying; if the native instruction with plain copies is not clearly faster, say so before designing an API around it.
4. Only then choose the API, with the owner. Candidates, smallest first: the native instruction behind `mxu_muladd!` only (no new name); the scoped accumulator of [codex_blackwell_brief.md](api_design.md#codex-blackwell-brief) (two names); this proposal (three names and four new forms). Present what each cannot express and what each costs, with the measurement, and let the owner choose.
5. Implement with the smallest diff, the acceptance list above as tests, and a PTX check next to a benchmark after every change to the glue.

## How the owner wants this done

- Minimum code, nothing existing substantially altered, no repeated code, the existing KernelAbstractions code as the model.
- Defaults follow what the hardware requires; tuning only through explicit arguments.
- Misuse is an error wherever that is free, and every error has a test.
- No performance numbers in docs or example comments; they go in `draft_pr.md`.
- The owner uses "MXU" and "block", not "tile".
- Report what was not run as plainly as what was.

<!-- END codex_brief.md -->

---

<a id="codex-blackwell-brief"></a>

<!-- BEGIN codex_blackwell_brief.md -->
# A workgroup-scoped accumulator for Blackwell

For the earlier KernelAbstractions MXU draft, I’d add two operations for kernels that opt into workgroup-wide accumulation on NVIDIA B200 (SM100). `with_mxu_accumulator` gives one workgroup ownership of an output tile for the duration of a Julia `do` block. `mxu_accumulate!` updates that tile in place. The draft’s `mxu_config` already selects the instruction, and its opaque operand fragments can hold registers on CUDA or a matrix and tile origin in the Julia fallback.

The reason to add a scope is the accumulator’s lifetime. On SM100, one elected thread issues an asynchronous `tcgen05.mma`. Both inputs can be staged in shared memory, and the accumulator lives in tensor memory (TMEM) across successive multiplies. A width of 128 describes a thread count. The scope also identifies which threads share a tile and when its storage is safe to release. [NVIDIA’s tcgen05 programming guide](https://docs.nvidia.com/cutlass/4.8.1/media/docs/pythonDSL/guides/mma/tcgen05_programming.html)

## Kernel sketch

Here `i` and `j` are the output tile’s origin, shared by the whole workgroup.

```julia
@uniform begin
    with_mxu_accumulator(cfg, 0f0) do acc
        for k in 1:mxu_shape(cfg)[3]:size(A, 2)
            a = mxu_load_a(cfg, A, i, k)
            b = mxu_load_b(cfg, B, k, j)
            mxu_accumulate!(acc, a, b)
        end
        mxu_store!(cfg, C, i, j, acc)
    end
end
```

- **Participation.** A kernel that assigns four independent tiles to four warps can use the earlier warp-level operations. A kernel that opts into the scope assigns one tile to the workgroup. The earlier draft’s `@uniform` lets padded lanes enter the block. The kernel must also give every participating thread the same tile origin and sequence of collective calls.
- **Ownership.** The existing value-returning `mxu_muladd` lets a caller compute two results from the same starting fragment and use both. If that fragment silently became a mutable TMEM address, the second call could overwrite the first result. The scoped `acc` makes that mutation explicit and ties the allocation to the whole K loop.
- **Completion.** In the loop above, the two loads can return tile references. The CUDA extension can cooperatively stage both inputs, make the writes visible to the matrix instruction, and wait for the multiply to finish before overwriting either input buffer. `mxu_store!` waits for the result and copies it out. Scope exit releases TMEM after outstanding uses finish. NVIDIA’s single-workgroup example uses ordinary cooperative copies and one staging buffer per operand. [NVIDIA’s worked SM100 example](https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/blackwell/01_mma_sm100.cu)

## First implementation and checks

Start with one workgroup per output tile and one native instruction shape with FP16 inputs and FP32 accumulation. TMA copies and double buffering can be evaluated separately. Native B200 execution and performance are unverified.

| Case | What to check on hardware |
| --- | --- |
| Two successive K tiles with different data | Compare with the sum of the two tile products. Reusing a buffer too early can corrupt the first product. |
| Partial M, N, and K tiles | Out-of-range inputs contribute zero, and stores touch only valid output elements while the whole workgroup participates. |
| K = 0 with a nonzero initial value | Every valid output element receives the initial value even though no multiply is issued. |

<!-- END codex_blackwell_brief.md -->

---

<a id="coop-brief"></a>

<!-- BEGIN coop_brief.md -->
# Two kinds of matrix units, and a `mxu_coop.jl` for the second

Status: an idea from discussion on 2026-12-07. The split of `src/mxu.jl` into `mxu.jl`
and `mxu_thread.jl` was done since (a pure move of code). **`mxu_coop.jl` does not exist
and nothing of the cooperative family is implemented.** Nothing here was run on Apple, Hopper, Blackwell or Intel hardware.

## The observation

The kernel author writes the same five calls on every device:

```julia
c = mxu_fill(cfg, 0)
for k in ...
    a = mxu_load_a(cfg, A, i, k)
    b = mxu_load_b(cfg, B, k, j)
    c = mxu_muladd(cfg, a, b, c)
end
mxu_store!(cfg, C, i, j, c)
```

Behind them, the hardware interfaces fall into two families.

| | Thread-owned | Cooperative ("coop") |
|---|---|---|
| Who holds the matrix | every thread holds a few elements in its own registers, in a documented pattern | the group of threads holds it together; which thread holds what is hidden |
| Load | each thread reads its own elements | one operation reads a whole block from memory |
| Edge of the matrix | free: a thread beyond the edge takes zero and skips its store | a block load would read beyond the matrix, so the block has to be put somewhere with zeros first |
| Devices | NVIDIA `mma.sync` (Volta to Ada, and Hopper/Blackwell cards too), AMD WMMA/MFMA, the software path | Apple SIMD-group matrices (Metal), Blackwell `tcgen05`, Hopper `wgmma`, OpenCL `cl_khr_cooperative_matrix` (Intel GPUs), NVIDIA's older `wmma` |

Everything wired today is thread-owned. The second family is what a future Metal, Blackwell
or OpenCL adapter would need.

## The proposed split

| File | Content | Exists |
|---|---|---|
| `mxu.jl` | what both families share: `MXUConfig`, `mxu_config`, `mxu_shapes`, the five function names, `mxu_index`, `mxu_count` | yes |
| `mxu_thread.jl` | the thread-owned family: `mxu_get` / `mxu_set!` per thread, and the software path | yes |
| `mxu_coop.jl` | the cooperative family: the few helpers below | no |
| `mxu_blocks.jl` | what a kernel otherwise handles itself (`mxu_blocks`, `mxu_localmem`, `mxu_copyto!`, `factor`, `shape`); works on both families | yes |

A backend's glue uses one family or the other. The kernel author sees no difference.

## What `mxu_coop.jl` would contain

For this family the loads are only notes ("block of `A` at `(i, k)`"), as in the software
path already, and `mxu_muladd` does the work. The helpers a backend's glue would call:

1. **Is this block fully inside the matrix?** A comparison of the block's corner and size
   with the size of the array.
2. **Stage a block.** The threads of the MXU copy the block into the MXU's slot of a
   scratch area in shared memory, writing zero beyond the matrix, followed by a barrier.
   The block load then reads from the scratch.
3. **Unstage a result.** The reverse for a store at the edge: the block is stored to the
   scratch, barrier, and each thread copies only the elements inside the matrix.
4. **The scratch itself.** One slot per MXU of the workgroup, sized at compile time from
   the static workgroup size. A dynamic workgroup size is an error for such a
   configuration.

Decided in discussion: staging is done per block; the barrier is `KI.sub_group_barrier()`
where an MXU is one sub-group; the scratch is sized from the static workgroup size.

## How each device would use it

| | Metal (SIMD-group matrices) | Blackwell `tcgen05` | OpenCL cooperative matrix |
|---|---|---|---|
| MXU | 32 work-items | 128 work-items | one sub-group |
| Block fully inside the matrix | loaded and stored directly, no scratch | staged (the instruction only reads shared memory) | loaded and stored directly |
| Block at the edge | staged | staged | staged |
| Result | the group's matrix value | tensor memory | the group's matrix value |
| Extra | none | allocate and free tensor memory around the kernel; wait for the multiply | none known |

**Metal in more detail.** Metal.jl's main branch already has what is needed: 8×8 SIMD-group
matrices for `Float16`, `Float32` and `BFloat16`, with load, store and
multiply-accumulate. The adapter in `ext/MetalExt.jl` would be: `mxu_shapes` reporting
8×8×8, lazy loads, `mxu_muladd` loading both blocks (directly, or through the scratch at
the edge) and multiplying, and `mxu_store!` storing directly or through the scratch. This
follows the proposal in `metal_integration.md`. The "Neural Accelerators" of M5 and A19
are a different interface (`matmul2d`) and not part of this.

**Blackwell** is described separately in [brief_blackwell_v3.md](nvidia_design.md#brief-blackwell-v3).

## Open points

- **A barrier per MXU.** Staging only at the edge means the MXUs of a workgroup do
  different things. That needs a barrier of sub-group scope that is independent of the
  other sub-groups. Where a backend only has the workgroup barrier (PoCL today: it
  executes sub-group barriers as workgroup barriers), every block has to be staged.
  Whether Metal.jl exposes a SIMD-group barrier is not confirmed.
- **Is it faster on Apple?** Whether the SIMD-group multiply beats a plain kernel on M1
  to M4 is unknown. Someone with a Mac should measure that before the adapter is written.
- **Blocks made of several instructions (`factor`, `shape`).** They keep several
  accumulators alive and call the multiply from several places; how many scratch slots
  that needs has not been worked out.
- **Is the split worth it now?** Without a cooperative backend in the tree,
  `mxu_coop.jl` would have no user. Splitting `mxu.jl` into `mxu.jl` and `mxu_thread.jl`
  is a pure move of code and could be done at any time; the helpers should come with the
  first backend that needs them.

<!-- END coop_brief.md -->

