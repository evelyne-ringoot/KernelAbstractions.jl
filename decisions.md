# Decisions

The owner rejected [Blackwell v2](nvidia_design.md#brief-blackwell-v2) because of complexity.

## Review status

The owner confirmed that all items in the former `codex_review.md` are resolved.

---

<a id="full-agent-debrief-claude"></a>

<!-- BEGIN full_agent_debrief_claude.md -->
# Debrief: portable matrix-multiply units (MXUs) in KernelAbstractions.jl

Written by Claude on 2026-12-07 for an agent that redevelops this extension from scratch.
It holds what was built, why, what the owner decided, what went wrong, and what is not
known. It is a handover of knowledge, not a specification: the owner's words (quoted)
outrank everything else here.

**Read this first.**

- Everything is **uncommitted** in the working tree of branch `er/tensorcores` (base
  `5f610a0`, which is `main`; KernelAbstractions 0.10.9). The owner said: keep it
  uncommitted until asked.
- Updated on 2026-12-09 with the last code agent's report. The final tree (last source
  edit 2026-12-07 16:40) passed one full verification on 2026-12-07/08: see 7.1. Source
  quoted here matches that tree.
- Hardware actually run: one NVIDIA RTX 4060 Laptop (sm_89) and the CPU through PoCL.
  Nothing else: no AMD, no Volta/Turing, no H100/B200, no Intel GPU, no Apple device.
- Where I state a hardware fact without having run it, it is from vendor documentation
  or from another agent's reading of it. I say which.

---

## 1. What the owner wants

Goal (2026-12-02): tensor cores and their equivalents on other vendors usable from a
portable `@kernel`, with a software fallback on devices that have none.

Standing requirements, in the owner's words:

- "add the very minimum amount of code that is neeeded, do not substantially alter
  anything existing and follow the existing contracts of the library"
- "keep code abstract (meaning do not rewrite the same type of code twice, maximum code
  quality, use metaprogramming etc to achieve this) and short, succint, add or change the
  minimal amount of code possible to get a quality,reliabla implementation"
- "use the existing kernelabstractions code as examples of high-quality abstract code and
  follow the model"
- "and finally keep verifying performance"
- No padding by the user: "any padding should happen by threads declaring a register
  zero instead of loading a non-existent element".
- Any block shape must work; the hardware runs its own shape; defaults follow what the
  hardware requires, and tuning is an explicit argument ("one following the instruction
  the hardware requires, and one where the user can benefit from multiple instructions
  ... but needs to pass themselves the factor").
- Misuse must fail, and failure cases must be tested. Misuse should be an error wherever
  that is free.
- "it should be easy for an end user to use these abstractions, both on global and
  shared memory". Files and comments short and precise.
- Precise wording in docs: say what the software path actually does, and whose shape is
  meant. No performance numbers in docs or example comments; they go in the PR text only.
- `lib/KernelInterface` stays untouched; everything lives in KernelAbstractions.
- Out of scope, explicitly: phone and embedded GPUs; NPUs / neural engines.

The owner reacts strongly to complexity. Their verdict on one of my designs: "this is a
mess ... none of this makes any sense and this is wildly unncessarily complicated". See
section 11 for what that taught me.

## 2. The codebase you are extending

- This KernelAbstractions has a device interface layer in `lib/KernelInterface` (`KI`):
  `KI.get_local_id()`, `get_group_id()`, `get_local_size()`, `get_num_groups()` (named
  tuples with `.x`), `KI.localmemory(T, Val(dims))`, `KI.barrier()`,
  `KI.sub_group_barrier()`, `KI.supports_subgroups(backend)`, `KI.sub_group_size(backend)`,
  `KI.max_work_group_size(backend)`, `KI.supports_independent_subgroups(backend)`.
- `@localmem T dims` is `KI.localmemory(T, Val(dims))`; `@synchronize` is `KI.barrier()`.
  So library functions called from a kernel can use shared memory and barriers directly.
  `KI.localmemory` documents: each call site has its own memory; a function containing
  the call, called from several places, may get the same or different memory depending on
  inlining, "don't rely on either".
- These device functions have no host method: calling them outside a kernel is a
  `MethodError`. That is what makes MXU functions fail on the host.
- Launching is in `src/launch.jl` and `src/backend_launch.jl`: launch types `LinearLaunch`
  and `NDLaunch`, `select_launch`, `launch_kernel`, `validindex`. The closest existing
  analogues to follow in style are `src/groupreduction.jl` (collectives), `src/launch.jl`
  and `src/backend_launch.jl`.
- `@kernel` (`src/macros.jl`) builds the device function: `__active_lane__ =
  __validindex(__ctx__)`, then the body, then `return nothing`. Top-level `@uniform`
  statements run for all work-items, including those that are not valid indices.
- The CPU backend is PoCL (bundled). It executes sub-group operations as workgroup
  operations: `KI.supports_independent_subgroups(::POCLBackend) = false`.
- GPU backends are separate packages. This work adds package extensions:
  `ext/CUDACoreExt.jl` (new; `CUDACore` weak dependency, compat "6.5") and additions to
  the existing `ext/AMDGPUExt.jl`.

## 3. The design as built

### 3.1 Concepts

- **MXU**: `Width` consecutive work-items that hold a block together. On NVIDIA it is a
  warp (32 threads); without sub-groups it is 32.
- **Block**: an `M×K` piece of `A`, a `K×N` piece of `B`, an `M×N` piece of `C`. Blocks
  are opaque values that the kernel only passes on.
- **Configuration**: `MXUConfig{M, N, K, TA, TC, Width, Instruction}`, a singleton type
  created on the host by `mxu_config(backend, TA, TC; factor, shape)` and passed to the
  kernel as an argument. The presence of this argument is what makes a launch an MXU
  launch. `Instruction` is `Nothing` (software), an `MXUConfig` type (the block is
  multiplied in parts of that device instruction), or a backend type (the instruction
  itself; only backends implement methods for these).

### 3.2 What a kernel author writes

```julia
@kernel function matmul!(C, @Const(A), @Const(B), cfg)
    @uniform for (i, j) in mxu_blocks(cfg, C)
        c = mxu_fill(cfg, 0)
        for k in 1:mxu_shape(cfg)[3]:size(A, 2)
            c = mxu_muladd(cfg, mxu_load_a(cfg, A, i, k), mxu_load_b(cfg, B, k, j), c)
        end
        mxu_store!(cfg, C, i, j, c)
    end
end
cfg = mxu_config(backend, eltype(A), eltype(C))
```

or, with the coarse call added last (owner's decision, 2026-12-07):

```julia
@uniform for (i, j) in mxu_blocks(cfg, C)
    mxu_muladd!(cfg, C, A, B, i, j)        # block of C += rows of A * columns of B
end
```

Rules that `@kernel` enforces at macro expansion (`check_mxu`, `MXU_FUNCTIONS`): MXU
calls must be in a top-level `@uniform` statement (not nested in another statement), with
a kernel argument as the configuration, in a kernel without `unsafe_indices = true`.
Reason: every work-item of an MXU must execute them, padding included, and only top-level
`@uniform` statements run on padding.

### 3.3 API (public, not exported, prefix `mxu_`; decided)

| Function | Purpose |
|---|---|
| `mxu_config(backend, TA, TC; factor = (), shape = nothing)` | configuration for the active device; `factor` and `shape` are mutually exclusive; software default shape `(32, 32, 16)`; prints a one-time `@info` (group `:mxu_software`) when it falls back to software |
| `mxu_shapes(backend, TA, TC)` | shapes of the device's instructions, default first; `()` means software. The hook a backend implements |
| `mxu_shape(cfg)`, `mxu_width(cfg)` | `(M, N, K)`; work-items per MXU |
| `mxu_index(cfg)`, `mxu_count(cfg)` | which MXU of the launch (global, counted workgroup by workgroup); how many |
| `mxu_load_a`, `mxu_load_b`, `mxu_fill`, `mxu_muladd`, `mxu_store!` | the five functions |
| `mxu_muladd!(cfg, C, A, B, i, j)` | the loop over `k` with the five, and a store that adds (`MXUAdd` wrapper whose `mxu_set!` adds) |
| `mxu_blocks(cfg, C)` | iterator of block positions for the calling MXU; every MXU of a workgroup gets equally many (extras lie beyond `C`), so they reach the same barriers |
| `mxu_copyto!(cfg, shared, X, i, j)` / `(cfg, X, i, j, shared)` | copy a block to/from shared memory with the work-items of the MXU |
| `mxu_localmem(cfg, array3d)` | the calling MXU's matrix in a 3-D `@localmem` array (formerly `mxu_tile`; needs a static workgroup size) |

Backend-internal: `mxu_get(T, X, i, j)` (zero beyond the matrix) and `mxu_set!(X, i, j,
x)` (no store beyond the matrix), `mxu_available`, `MXUBlock`, `PartMXU`, `SoftMXU`.

Removed again, do not reintroduce without asking: `mxu_sync` (see 9.3), `mxu_tile`
(renamed), `mxu_shape(backend, TA, TC)`.

### 3.4 Files

| File | Content |
|---|---|
| `src/mxu.jl` | what all kinds of units share: `MXUConfig`, `mxu_config`, `mxu_shapes`, declarations and docstrings of the five, `mxu_index`, `mxu_count`, `mxu_available`, the `unsafe_indices` query, `check_mxu` |
| `src/mxu_thread.jl` | units where each work-item holds its elements in its own registers: `mxu_get` / `mxu_set!`, and the software implementation |
| `src/mxu_blocks.jl` | on top: `mxu_blocks`, `mxu_muladd!`, shared-memory helpers, and blocks multiplied in parts (`PartMXU`, `factor`, `shape`) |
| `src/launch.jl`, `src/backend_launch.jl` | `MXULaunch{T, Width}`, `argument_mxu`, `mxu_launch`, `hardware_items`, `compiler_options(obj, launch)` |
| `src/macros.jl` | the two `check_mxu` calls; `callee_name` factored out of `is_macrocall` |
| `ext/CUDACoreExt.jl` | NVIDIA `mma.sync`, one table, about 100 lines |
| `ext/AMDGPUExt.jl` | AMD WMMA (and MFMA), never run |
| `test/mxu.jl`, parts of `test/runtests.jl`, `test/testsuite.jl` | tests |
| `examples/tensor_matmul.jl`, `tensor_matmul_shared.jl`, `tensor_matmul_benchmark.jl` | examples and the portable benchmark |
| `docs/src/{api,kernels,implementations,index}.md` | documentation |

The split into `mxu.jl` and `mxu_thread.jl` is the owner's idea: a later `mxu_coop.jl`
would hold units with block loads (section 8.4). It does not exist.

### 3.5 Launch mechanics

- `argument_mxu(args)` is `@generated`: it returns the `MXUConfig` among the kernel
  arguments or `nothing`, as a constant, so launches of other kernels are unchanged.
- An MXU kernel goes through the existing `launch_kernel` behind
  `Base.inferencebarrier`, with an `MXULaunch` from `mxu_launch`. That function gets the
  kernel without its function (`sizes_only(obj)`) and `f` as `@nospecialize`, so it is
  compiled once for all kernels.
- MXU kernels are launched on a 1-D grid whatever the shape of the user's
  `ndrange`/workgroups; `MXULaunch` indexes like a `LinearLaunch`, and multi-dimensional
  ndranges keep working for the user. `@index` is not redefined to count padding.
- `hardware_items` pads the hardware workgroup to a multiple of `Width`. Padding
  work-items are never valid (`validindex`), but top-level `@uniform` statements run on
  them, which is exactly what the MXU functions need.
- A requested workgroup size that is not a whole number of MXUs gives a `@warn`
  (`maxlog = 1`, `_id = (f, items)`, `_group = :mxu_padding`). Not for tuned sizes.
  Owner: keep this policy (pad up, warn once).
- Errors at launch (`ArgumentError`): a configuration whose instruction the active
  device lacks (`mxu_available`); a kernel defined with `unsafe_indices = true` (found
  through a method `f(::UnsafeIndicesQuery)` that `@kernel` adds, like
  `uses_collectives`); padding together with group reductions/scans.

### 3.6 The software path (`SoftMXU`)

- Loads are lazy: `mxu_load_a` returns `(Val(:a), A, i, j)`. `mxu_muladd` does the work.
- The `M×N` block of `C` is split into equal `m×n` rectangles, one per work-item, held as
  an `NTuple` in registers. `mxu_rectangles(M, N, Width)` picks the grid: smallest
  rectangles, then fewest loads `m + n`, then smallest `P`. Per term `k` a work-item
  loads `m` elements of `A` and `n` of `B` for `m * n` multiply-adds. This reuse is what
  fixed the owner's complaint that the fallback was "the slowest possible method".
- No shared memory, no barrier, no communication between work-items.
- This lazy-load shape is the natural model for any hardware whose multiply reads
  operands from memory (section 8.4).

### 3.7 Blocks made of several instructions (`PartMXU`)

`factor = (2, 4)` or `shape = (M, N, K)` gives a block multiplied in parts of the device
instruction. `mxu_config` always wraps: even a single instruction goes through this
layer, so a backend's functions receive an `MXUBlock` wrapper (fields `parent, i, j,
size`; zero beyond the matrix **and** nothing beyond its own size), not the raw matrix.
Operands are shared between the parts, which is where the speed-up comes from: on the
RTX 4060, factor (4, 8) was about four times the default instruction (section 7.3).

### 3.8 Shared memory

For kernels that stage blocks themselves (`examples/tensor_matmul_shared.jl`):

```julia
@uniform mxus = cld(prod(@groupsize()), mxu_width(cfg))
as = @localmem eltype(A) (M, K, mxus)
@uniform a = mxu_localmem(cfg, as)
```

Needs a static workgroup size, because `@localmem` needs compile-time dimensions.

## 4. Backend glue

### 4.1 NVIDIA (`ext/CUDACoreExt.jl`)

- Uses `mma.sync` through LLVM intrinsics `llvm.nvvm.mma.m{M}n{N}k{K}.row.col.{name}`,
  not `wmma`: with `mma` it is specified which elements each thread's registers hold, so
  threads load their own elements and take zero beyond the matrix. That is the whole
  trick behind "no user padding".
- One table generates everything with `@eval`:

  | TA → TC | name | shapes (min. compute capability) |
  |---|---|---|
  | Float16 → Float32 | `f32.f32` | 16×8×16 (8.0), 16×8×8 (7.5), 32×8×4 (7.0) |
  | Float16 → Float16 | `f16.f16` | the same |
  | BFloat16 → Float32 | `bf16` | 16×8×16, 16×8×8 (8.0) |
  | Float64 → Float64 | `f64` | 8×8×4 (8.0) |
  | Int8 / UInt8 → Int32 | `s8` / `u8` | 16×8×32, 16×8×16 (8.0), 8×8×16 (7.5) |

- `position(e, p, M)` gives the (row, column) of element `e` of the calling thread;
  `registers`, `pack`, `elements` build and unpack the register tuples.
- Volta: `m8n8k4`, of which a warp computes four; modelled as one 32×8×4 block. With
  `Float32` accumulators bit 1 of row and column are exchanged in the store. Tested for
  correctness on sm_89 only (which also executes it); never on a Volta.
- Capability 7.5 cards without tensor cores (GTX 16xx, T400–T2000) cannot be told from
  those with them except by name: only names matching `RTX` or the word `T4` get the
  instructions. Tested with sample names only.
- Deliberately not wired: TF32 for Float32 (uses 19 bits of the mantissa), `.satfinite`
  (integers wrap as in Julia), sub-byte and FP8 types, `wmma`, `wgmma`, `tcgen05`.
- `BFloat16` is taken from `CUDACore.BFloat16`; no new dependency.
- Owner's decision: Float64 stays on the instruction when the user asks for MXUs, although
  the software path measured faster on the RTX 4060 (246 vs 220 GFLOP/s).
- Expected PTX per thread for a one-block kernel (the regression guard): 16×8×16 has 12
  `ld.global`, 4 `st.global`, 1 `mma.sync`; 16×8×8 has 6 / 4 / 1; Volta 32×8×4 has
  8 / 8 / 1; factor (2, 4) has 32 / 32 / 8. No `call` other than exception reporting, no
  `st.local`. CUDA.jl 6.6.0 reports exceptions inline: 8 more global stores, no call.

### 4.2 AMD (`ext/AMDGPUExt.jl`)

WMMA through AMDGPU.jl's `WMMA_RDNA3` module for RDNA 3 (Float16→Float32,
BFloat16→Float32, 16×16×16, wave32), MFMA through LLVM intrinsics for Instinct. **Never
run on any AMD GPU.** Only compiled offline for gfx1100, gfx90a, gfx942 and checked for
one matrix instruction per kernel in the assembly. The host side that reads the device's
architecture and wavefront size was not executed either.

Instinct (gfx90a, gfx94x; wavefronts of 64): MFMA with three rows, Float16→Float32
16×16×16, BFloat16→Float32 16×16×16 (`bf16.1k`), Float32→Float32 16×16×4. The layout was
read from AMD's matrix instruction calculator, not executed. Not wired, with reasons in
`draft_pr.md`: Int8 (`mfma.i32.16x16x16i8` cannot be selected for gfx942, where it is a
16×16×32 instruction), Float64 MFMA (other layout of C), MI100 / gfx908 (other BFloat16
instruction), and RDNA 4 (it would have the same `MXUConfig` type as RDNA 3 with other
registers, so it needs a type parameter to tell them apart).

## 5. Pitfalls that cost real time

1. **Closures in device code must be force-inlined** (`@inline` inside the closure, or
   `@inline f(x)` at the call site). `foreach` / `map(f, range)` are not. A de-duplication
   refactor of the CUDA glue left two closures as real calls: all tests passed and it was
   25–150× slower. Only the benchmark and the PTX showed it. After touching glue: check
   the PTX counts above and benchmark.
2. **`ptxas` miscompiles** `zext(mul.hi.u32(x, c)) - y` at -O1 and above when the low 32
   bits of the run-time 64-bit `y` are zero: the high word is off by -2^32, seen as
   `CUDA_ERROR_ILLEGAL_ADDRESS`. It arises from `e ÷ M` with a non-power-of-two `M`
   followed by subtracting a run-time value; adding is compiled correctly. Seen in all
   builds tried from 2024-03 to 2026-10. Julia 1.10 (LLVM 15) emits other code and does
   not hit it. `draft_ptxas_issue.md` has the reproducer. Test kernels add offsets.
3. **Native methods must not be `@device_override`s of the software methods.** Julia
   constant-folds with the host method, giving silently wrong code. They are ordinary
   methods selected by the `Instruction` type parameter.
4. **Method specificity:** `f(ctx, ::MXULaunch{T}) where {T}` is not more specific than
   an existing `f(ctx, ::Union{LinearLaunch, NDLaunch, MXULaunch})`; Julia silently calls
   the union method. Write `::MXULaunch`. Only a test that flags padding work-items
   caught it.
5. **Do not replace `(threadIdx().x - 1) % 32` by `laneid()`** in the glue. The register
   read has no range information, so LLVM no longer folds the bounds checks (PTX of
   16×8×16 grew from 393 to 494 lines). Tests pass either way. Same theme on AMD:
   `lane() % 16`.
6. **Anything `@kernel` computes for the MXU check must stay lazy**, inside the closure
   that only runs for MXU calls. Hoisting `map(first ∘ splitarg, args)` made the
   expansion of every kernel about 3% slower.
7. **A `StepRange` with a run-time stop that LLVM cannot bound** brings a non-inlined
   `overflow_case` call into the PTX. Shift the start and add the offset to the elements.
8. **CUDA's `@Const` arrays are `CUDACore.Const`** (field `a`), not
   `Base.Experimental.Const`.
9. **An untestable mutation:** reversing the element order inside the registers of both
   `mma` operands gives the same dot product. Tests cannot detect it; not a test gap.
10. **The machine:** timings are noisy (an unchanged control varied 30–40% within
    minutes). Measure a control interleaved in the same run, several rounds, take the
    best. 16 GB RAM: one Julia process with CUDA at a time. The repository is under
    OneDrive: `docs/make.jl` once failed with `rm("build")` EACCES; delete `docs/build`
    and rerun. `gh` is not installed; use anonymous `curl` to the GitHub API.

## 6. Decisions log

Settled by the owner (date of decision):

- Everything in KernelAbstractions, KernelInterface untouched (12-02).
- Name prefix `mxu_`; public, not exported (12-03, confirmed 12-07). "the whole use of
  tile is confusing, replace it with mxu".
- `MXUConfig{M, N, K, TA, TC, Width, Instruction}` with self-explanatory parameters
  (12-03).
- Default shape is the hardware's instruction; `factor` / `shape` are explicit opt-ins,
  mutually exclusive; software default 32×32×16 (12-03).
- Misuse outside top-level `@uniform` is a macro-expansion error (12-03).
- `unsafe_indices` with an MXU configuration must be caught, not just documented (12-07);
  it is a launch-time `ArgumentError`.
- Workgroups are padded up to whole MXUs with a one-time warning (12-04, kept 12-07).
- Falling back to software prints a one-time message (12-07). I chose `@info`.
- Float64 stays on the instruction (12-07).
- Two files, then three: `mxu.jl` / `mxu_blocks.jl` (12-07), then `mxu_thread.jl` split
  out (12-07).
- `mxu_tile` → `mxu_localmem` (12-07).
- `mxu_muladd!` goes into this PR (12-07).
- MXU functions must not be callable outside a kernel (12-07). The software loads call
  `KI.get_local_id()` through `mxu_device(x)` for that, which leaves no trace in device
  code.
- Verify once, at the end, not after every change (12-07): "can you just verify once".
- Phone and embedded GPUs excluded; NPUs removed from all lists (12-07).
- OpenCL is relevant only for Intel GPUs and CPU matrix units; do not frame it as "GPU
  backends move to OpenCL" (12-07).
- Collectives being checked per function, not per method: only a short "noted
  shortcomings" entry in the PR (12-07).
- No Blackwell design is preferred: "theyre all proposals" (12-07).

Reversed, so you do not repeat the loop:

- `mxu_sync` was decided, implemented, and removed the same day (section 9.3).
- A wait function / buffer arguments / hidden staging in the loads were all discussed
  and dropped.

## 7. Verification

### 7.1 How it was verified

- MXU tests on Julia 1.12, 1.10 and 1.13 (juliaup: `julia`, `julia +1.10`,
  `julia +release`), on PoCL and CUDA. Final tree: 9717/9717 on all three (CPU 1937,
  CUDA 7780), reported by the last code agent; I did not rerun it myself. Before the
  changes of 12-07 the suite had 8214 tests.
- Outside a kernel every MXU function throws a `MethodError` (the device queries have no
  host method). A clearer message was not possible without device cost.
- `mxu_muladd!` against the hand-written loop: the same stores and `mma.sync`, plus one
  load of `C` per element the thread holds (default instruction: 16 instead of 12 global
  loads per thread). No speed difference was established on this noisy machine.
- Full `Pkg.test` on 1.13 and 1.10; examples; docs build; Runic formatting; AMD offline
  compile; the PTX guard; sweeps over matrix and block shapes; mutation testing (34 of 35
  mutants killed; the survivor is the equivalent mutation of pitfall 9).
- `test/runtests.jl` has a fake backend (`MXUBackend`, sub-group size 8, shapes
  `((4, 4, 4), (8, 2, 4))`) to test `mxu_config` selection without hardware.
- Test themes in `test/mxu.jl`: configurations × matrix sizes × launches; arbitrary
  shapes; zeros beyond a matrix; shared memory with 1–3 MXUs per workgroup; padding
  warning; `unsafe_indices`; outside a kernel; misuse per function; other element types;
  `mxu_blocks` with 1, 6, 9, 20 MXUs; hardware workgroups of odd sizes; with a
  collective; the software message; the tensor-core name rule.
- Results are compared exactly where the arithmetic allows (integers; floats with values
  chosen so sums are exact), because hardware and software may round differently.

### 7.2 Cost of the change

Final tree against `main` (Julia 1.12.7, three alternating fresh processes each):
`compilecache` median 94.3 s vs 94.4 s; `using` about 1.0–1.3 s for both; cache 323 kB +
29.08 MB vs 351 kB + 29.44 MB (+1.2 %); functions 197 → 237, methods 276 → 334. (An
earlier measurement with another method gave 27.0 s vs 27.0–27.5 s; compare only within
one method.)
The CUDA extension precompiles in 3.0–3.3 s once and costs 1.1–1.5 ms per session.

### 7.3 Performance on the RTX 4060 Laptop (Float16 → Float32, n = 4096)

Single, possibly disturbed run: existing `matmul.jl` 378, `performant_matmul.jl` 718, MXU
default 3 240, best factor (4, 8) 13 800, CUBLAS 26 800 GFLOP/s. Earlier, on a quieter
machine: 3 900 and 16 700 for the two MXU rows. Take the ratios, not the digits. The
benchmark script (`examples/tensor_matmul_benchmark.jl`) does an exact 70×70 check before
timing and is meant to be run unchanged on other hardware.

Where the time goes: loading. With the default instruction most of the kernel is threads
reading elements; `factor` wins by sharing loaded operands.

## 8. Hardware knowledge

### 8.1 Coverage

| Group | State |
|---|---|
| NVIDIA Ampere, Ada | wired, run (RTX 4060 Laptop only) |
| NVIDIA Turing | wired, never run |
| NVIDIA Volta | wired (32×8×4), correctness on sm_89 only |
| NVIDIA Hopper, Blackwell | run through `mma.sync` per documentation; never run; native `wgmma` / `tcgen05` not wired |
| NVIDIA GTX 16xx class, before Volta | software |
| AMD RDNA 3 | wired, compiled only |
| AMD Instinct MI200 / MI300 | wired (MFMA), compiled only |
| AMD RDNA 4, MI100 | software; not wired |
| Intel Arc / Flex / Max (XMX) | software; needs the OpenCL / SPIR-V route |
| Apple GPUs M1–M4 | software; have SIMD-group matrices, adapter feasible, not written |
| Apple GPUs M5 / A19 | additionally "Neural Accelerators" through `matmul2d` |
| CPUs (PoCL) | software, run on x86 without AMX; AMX and SME not reachable |

A formatted version is published as an artifact, "MXU hardware coverage"
(https://claude.ai/artifact/7A9mHmMf13WRLRd8VXuqZW); its Volta and GTX rows are outdated.

### 8.2 OpenCL, SPIR-V, PoCL (details: [opencl_issue.md](opencl.md#opencl-issue))

- OpenCL does have a matrix interface: `cl_khr_cooperative_matrix` (announced 2026-04-29
  by Arm, Intel, Qualcomm; merged into the OpenCL docs on 2026-12-01; not final). Scope is
  the sub-group; shapes are queried from the device. `SPV_INTEL_joint_matrix` has been in
  LLVM's SPIR-V back-end since 2024-12.
- No work on it in PoCL was found (search of 2026-12-07). So AMX (Intel CPUs) and SME
  (Arm, Apple M4) are not reachable through KernelAbstractions today.
- I was wrong about this at first ("OpenCL has no matrix instruction"). Check primary
  sources before stating what a standard lacks.
- Related KernelAbstractions PRs: #864 "Add tiles" (large, conflicts), #990 (sub-group
  width only guaranteed to kernels that request one), #994 (dynamic local memory, draft).

### 8.3 Apple

- SIMD-group matrices (8×8, held by a SIMD-group of 32 threads) exist since the M1.
  Metal.jl's main branch has the intrinsics (`air.simdgroup_matrix_8x8_*` for Float16,
  Float32, BFloat16), `MtlSimdgroupMatrix`, load / store / multiply-accumulate, and a
  kernel using `matmul2d`. Metal has no Float64.
- `metal_integration.md` (someone else's; **read-only**, the owner said "do not
  change!!") proposes an adapter: 8×8×8, direct load/store for full blocks, staging in
  threadgroup memory with a SIMD-group barrier for clipped blocks.
- Unknown and needed before writing it: whether the SIMD-group multiply beats a plain
  kernel on M1–M4, and whether Metal.jl can emit a barrier for one SIMD-group.
- I was wrong twice here ("no matrix unit", "unknown how Metal.jl could emit").

### 8.4 Two families of hardware interface ([coop_brief.md](api_design.md#coop-brief))

| | Thread-owned | Cooperative |
|---|---|---|
| Matrix held by | each thread, in its own registers, documented layout | the group, layout hidden |
| Load | each thread reads its elements | one operation reads a whole block from memory |
| Matrix edge | free (zero beyond, skip the store) | the block must be staged somewhere with zeros |
| Devices | `mma.sync`, AMD WMMA/MFMA, software | Metal SIMD-group matrices, `tcgen05`, `wgmma`, OpenCL cooperative matrix, `wmma` |

Everything wired is thread-owned. For the cooperative family the simplest fit is the
software path's shape: lazy loads, `mxu_muladd` (or `mxu_muladd!`) does staging and
multiply. Staging only at the edge needs a barrier per MXU that is independent of other
sub-groups; where only a workgroup barrier exists (PoCL), every block must be staged.

### 8.5 Hopper and Blackwell (details: [proposal_nvidia_mxu_abstraction.md](nvidia_design.md#proposal-nvidia-mxu-abstraction), with sources)

Read from NVIDIA's PTX ISA documentation by another agent; I did not verify it:

- `mma.sync` is accepted on sm_90 and sm_100. `wgmma` requires sm_90a and is **not**
  accepted on sm_100. `tcgen05` requires sm_100a (or sm_100f).
- `wgmma.mma_async`: executed by a warpgroup (4 warps, 128 threads); B only in shared
  memory, A in registers or shared memory, result in the warpgroup's registers;
  asynchronous (fence, commit_group, wait_group). No LLVM intrinsic for the multiply
  found.
- `tcgen05.mma`: issued by one thread; A and B in shared memory through descriptors;
  result in tensor memory (512 columns × 128 lanes per workgroup, 32-bit cells), which a
  single warp allocates and which must be freed before the kernel exits; reading it back
  (`tcgen05.ld`) needs four warps; completion through an mbarrier. Shapes M ∈ {64, 128},
  N up to 256 in steps of 8, K fixed by type. No Float64 on either.
- NVIDIA's own kernels use dedicated warps for loading, multiplying and reading back.
  Their simplest tutorial kernel does not: all threads copy to shared memory, one warp
  issues, everyone waits.

Open on hardware: whether CUDA.jl can emit the `a` targets and inline PTX; whether
several warpgroups of one workgroup may each issue the multiply; the cost of allocating
tensor memory; what a throwing kernel leaves behind; the speed of `mma.sync` there.

## 9. Design discussions and where they ended

### 9.1 The Blackwell briefs

Four proposals of equal standing, for an agent with such hardware (the general brief is
`brief_hardware_agents.md`):

- [brief_blackwell_v1.md](nvidia_design.md#brief-blackwell-v1): the open question; the agent proposes.
- [brief_blackwell_v2.md](nvidia_design.md#brief-blackwell-v2): MXU of 128, staging in the loads, deferred waits with two
  staging areas, `mxu_sync`. The owner found this too complicated.
- [brief_blackwell_v3.md](nvidia_design.md#brief-blackwell-v3): five functions unchanged, lazy loads, `mxu_muladd` stages,
  multiplies and waits; tensor memory through a wrapper around the kernel function at
  launch; "how to keep the asynchrony" as an open question to the agent. Lists five
  places where the source does not fit as easily as I had claimed.
- [brief_blackwell_v5.md](nvidia_design.md#brief-blackwell-v5): one coarse call `mxu_muladd!` that a backend overrides whole.
  There is no v4.

### 9.2 Findings that any Blackwell design has to face (from reading the source)

- `mxu_launch` does not return the kernel function; wrapping it for allocation/freeing
  has to happen where the kernel is compiled, and the function is also used by
  `prepare_arguments`, `uses_collectives`, `unsafe_indices`.
- With `factor`, several accumulators are alive per MXU.
- `mxu_fill(cfg, value)` takes any value, not only zero.
- `examples/tensor_matmul.jl` launches with a dynamic workgroup size by default.
- `mxu_index` is global over the launch; the index within the workgroup is what
  `mxu_localmem` computes.
- The width 32 is fixed in `mxu_config`, in the `mxu_shapes` docstring and in the CUDA
  glue's `MXU` alias.

### 9.3 The `mxu_sync` episode

I first rejected a wait function because it changes kernels. The owner then asked for a
model where every MXU may be asynchronous with an explicit `mxu_sync`. It was
implemented. On reflection it was unnecessary: `mxu_store!` (or the multiply itself) can
wait internally, and it was only non-additive API for hardware nobody had run. The owner
had it removed. Lesson: an API element is justified in a PR only if something in that PR
needs it, unless adding it later would break existing kernels and it is truly needed.

### 9.4 Buffers

Discussed and not adopted: an optional buffer argument to the loads so the user owns
staging memory. Arguments against: it leaks the hardware into every kernel; an argument
that is ignored on most devices cannot be tested there; two forms of every kernel; it
spreads to the store. It is purely additive, so it can come with the first backend that
needs it.

## 10. Review outcomes ([codex_review.md](#review-status), with my replies in the file)

Seventeen comments by another model; the owner said "DO NOT implement any of the
suggestions", then approved specific fixes. Valid and approved: the software path read
beyond its block (needs a reproducing test, and a PTX and speed check); a `Float64` gate
in the shared-memory test; the collectives limitation text; the padding warning being
once per kernel-and-size versus what the docs said; the `mxu_blocks` docstring; and the
`unsafe_indices` hole (a helper function calling MXU functions escaped the macro check,
hence the launch-time query). Workgroup-policy comments were the owner's decision: keep
padding up. The last code agent reports all of these as done, with tests, and the
software-path fix as leaving the generated code identical.

## 11. Working with the owner: what I learned

- **Simplest thing that fits the existing API.** For hardware that cannot be run, do not
  design optimisations up front. Propose the plainest mapping and put the rest as
  questions for whoever has the hardware. I lost most of a day adding staging areas,
  parity handles, wait functions and buffer arguments to an unbuilt, unmeasured backend.
- **Explain in plain steps.** When I wrote "called inside the kernel" versus "written
  inside the kernel", or "one area or two depending on inlining", it confused more than
  it helped. Say what a function does on each device, in a table, with a code snippet.
- **Check before asserting what something lacks.** Three of my errors were confident
  negatives (OpenCL, Apple, this laptop's CPU being "not Intel"; it is a Core
  i7-14650HX without AMX).
- **Read the code before calling something a problem.** I claimed `@localmem` only works
  in a kernel body; it is a plain function call.
- **Discussion is not a go-ahead.** The owner often says "as a conversation, no coding".
  Do not edit on a discussion question. A `sed` rename I started unasked was blocked.
- **Do not change files marked read-only** (`metal_integration.md`), and do not act on
  another reviewer's suggestions without the owner approving each.
- **One writer for the tree.** Everything is uncommitted, so parallel agents cannot use
  worktrees: one agent edits, others get copies and hand over patches or messages. A
  stopped agent's work is unverified until someone reruns the checks.
- **Keep verifying performance, but do not verify everything after every edit.** Quick
  targeted checks while working; one full pass at the end.
- **PR text holds the numbers; docs and examples hold none.**
- **Report honestly what was not run.** The owner plans runs on other hardware from
  these statements.

## 12. Working documents originally in the repository root (all untracked)

| File | What it is |
|---|---|
| `draft_pr.md` | the PR text: summary, usage, how it works, hardware support, related PRs, PoCL, OpenCL route, cost, testing, performance, limitations, questions for reviewers |
| `draft_ptxas_issue.md` | bug report for NVIDIA with reproducer |
| [opencl_issue.md](opencl.md#opencl-issue) | background on OpenCL / SPIR-V / PoCL for KernelAbstractions maintainers |
| `brief_hardware_agents.md` | brief for agents testing on other hardware (task 1 for everyone, per-hardware sections, the two Mac experiments) |
| `brief_blackwell_v1/v2/v3/v5.md` | the four Blackwell/Hopper proposals |
| [coop_brief.md](api_design.md#coop-brief) | the two-family idea and what a `mxu_coop.jl` would hold |
| [proposal_nvidia_mxu_abstraction.md](nvidia_design.md#proposal-nvidia-mxu-abstraction) | independent study of the three NVIDIA generations, with sources |
| [codex_review.md](#review-status) | external review with my replies |
| `metal_integration.md` | someone else's Metal proposal; read-only |
| [codex_brief.md](api_design.md#codex-brief) | another model's proposal (acquire / prepare / multiply / wait / store with slots and stages), with my review appended as "Claude brief and response" |
| [codex_blackwell_brief.md](api_design.md#codex-blackwell-brief) | another model's smaller proposal: a workgroup-scoped accumulator |
| [codex_opencl_brief.md](opencl.md#codex-opencl-brief) | another model's explanation of where KernelAbstractions uses OpenCL |

None of these are meant to be committed.

## 13. Not known, not done

- Any run on AMD, Volta, Turing, GTX 16xx, H100, B200, Intel or Apple hardware.
- Random sweeps and mutation checks on the final tree (last run on the 12-04 tree).
- Whether `mxu_muladd!` costs speed against the hand-written loop (a few percent are not
  excluded).
- Whether `tcgen05` or `wgmma` under any of the four proposals is faster than `mma.sync`.
- Whether SIMD-group matrices are faster than a plain kernel on Apple GPUs.
- A rerun of the benchmark on a quiet machine.
- Sorting the working documents before a PR; the PR itself; any commit.

## 14. If I started again

1. Read `src/launch.jl`, `src/backend_launch.jl`, `src/groupreduction.jl`,
   `src/macros.jl` and `lib/KernelInterface/src/device.jl` before designing anything.
2. Build the software path first, with lazy loads, and the launch in whole MXUs. Test
   with a fake backend that reports shapes. This fixes the API on the CPU alone.
3. Add the NVIDIA `mma.sync` glue from one table. Set up the PTX guard and an interleaved
   benchmark on the same day; they catch what tests cannot.
4. Add blocks in parts (`factor`, `shape`), then the shared-memory helpers, then
   `mxu_muladd!`.
5. Write misuse checks and their tests alongside each function, not afterwards.
6. Keep the PR text current as you go; it is the owner's main view of the work.
7. For every device you cannot run: wire only what can be compiled and checked offline,
   say so everywhere, and write a brief for someone who has it.
8. Ask before adding any public name.

<!-- END full_agent_debrief_claude.md -->

