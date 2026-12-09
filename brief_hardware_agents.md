# Brief: running and extending the MXU change of KernelAbstractions.jl on other hardware

You are picking up one piece of an ongoing change to KernelAbstractions.jl, on a machine
with hardware that the change was never run on. It adds portable matrix-multiply units
("MXUs": NVIDIA's tensor cores, AMD's WMMA and MFMA, and a software path everywhere else) to
`@kernel`s. It was developed and tested on one machine only: an NVIDIA RTX 4060 Laptop GPU
(sm_89) and an Intel Core i7-14650HX through the PoCL CPU backend.

Two things are wanted from you, in this order:

1. **Run what exists on your hardware and report.** For most devices this has never been
   done, and it is the most valuable result.
2. **Only if your device section below asks for it:** investigate, and if feasible
   prototype, what your hardware needs beyond what is wired.

Find your device in "What to do on your hardware", after the common parts.

## Getting the code

Everything is **uncommitted** on branch `er/tensorcores` of the working copy on the
development machine (base: upstream `main`). You need that working tree handed to you (a
patch or a pushed branch); a fresh clone does not contain it. Do not commit or push unless
the owner asks.

Files of the change:

- `src/mxu.jl`: what all matrix units share (configuration, the five functions, checks)
- `src/mxu_thread.jl`: the units whose work-items hold their elements in registers:
  `mxu_get` / `mxu_set!`, and the software implementation
- `src/mxu_blocks.jl`: on top of them, `mxu_blocks`, `mxu_muladd!`, shared memory per MXU, and composition of
  blocks from several instructions (`factor`, `shape`)
- `src/launch.jl`, `src/backend_launch.jl`, `src/macros.jl`: launch in whole MXUs, checks
- `ext/CUDACoreExt.jl`: NVIDIA glue; `ext/AMDGPUExt.jl`: AMD glue
- `test/mxu.jl`, the `mxu_config` testset in `test/runtests.jl`
- `examples/tensor_matmul.jl`, `examples/tensor_matmul_shared.jl`,
  `examples/tensor_matmul_benchmark.jl` (not run by the tests)
- `docs/src/kernels.md`, section "Tensor cores (MXUs)": read this first
- `draft_pr.md` in this directory: how it works, what is verified, the hardware
  tables, limitations. **It is the reference for what is wired and what was run**; where
  this brief and the draft differ, the draft is newer.
- [opencl_issue.md](opencl.md#opencl-issue) in this directory: background on OpenCL / SPIR-V / PoCL, for
  Intel GPUs and CPU matrix units

## The abstraction in one page

An **MXU** is `mxu_width(cfg)` consecutive work-items of a workgroup (on NVIDIA a warp of
32 threads, on AMD a wave) that together compute `C + A * B` for an `M×K` block of `A`, a
`K×N` block of `B` and an `M×N` block of `C`. The names are public but not exported.

```julia
cfg = mxu_config(backend, Float16, Float32)                   # blocks of one instruction of the device
cfg = mxu_config(backend, Float16, Float32; factor = (2, 4))  # blocks of 2×4 instructions

@kernel function matmul!(C, @Const(A), @Const(B), cfg)
    # MXU calls must be in top-level `@uniform` statements
    @uniform for (i, j) in mxu_blocks(cfg, C)   # the blocks of `C` of this MXU
        c = mxu_fill(cfg, 0)
        for k in 1:mxu_shape(cfg)[3]:size(A, 2)
            a = mxu_load_a(cfg, A, i, k)    # elements beyond the matrix are zero
            b = mxu_load_b(cfg, B, k, j)
            c = mxu_muladd(cfg, a, b, c)
        end
        mxu_store!(cfg, C, i, j, c)         # elements beyond the matrix are not stored
    end
end
```

- A kernel with an `MXUConfig` argument is launched on a 1-D grid with workgroups padded to
  a multiple of the MXU width. Matrices of any size work; the user pads nothing.
- **How a backend opts in:** it implements `mxu_shapes(backend, TA, TC)` (the instruction
  shapes of the **active device**, `()` if none) and the five functions `mxu_load_a`,
  `mxu_load_b`, `mxu_fill`, `mxu_muladd`, `mxu_store!` for the configuration of each shape.
  Without that, the same kernel runs the software implementation: ordinary arithmetic in
  the kernel, correct on every backend. `mxu_config` says so once, in an `@info` message.
- **How the existing glue works:** each thread loads the elements that the instruction's
  register layout assigns to it, straight from the matrices, and holds them in registers.
  The NVIDIA variants come from one table (element types, shapes, minimum compute
  capability); extend the table, don't add parallel code.

## What everyone runs (task 1)

Replace `<backend>` by your backend (`CUDABackend()`, `ROCBackend()`, `oneAPIBackend()`,
`MetalBackend()`, `OpenCLBackend()`, or `CPU()`).

1. **MXU tests** on the CPU backend and on your device: `test/mxu.jl`. It is written for the
   `Testsuite` module; see how `test/testsuite.jl` includes it and how `test/runtests.jl`
   calls the suite per backend. Use the Julia versions CI uses (1.10 and 1.13), and 1.12 if
   you can. Report pass / fail / error counts per version and backend. The count on the
   development machine is in `draft_pr.md`, "Testing".
2. **Examples** on your device: `examples/tensor_matmul.jl` and
   `examples/tensor_matmul_shared.jl`. Then the full `Pkg.test`.
3. **Which path is taken.** Report `mxu_shapes(<backend>, Float16, Float32)` and the same
   for the other pairs (`Float16`→`Float16`, `BFloat16`→`Float32`, `Float32`→`Float32`,
   `Int8`→`Int32`, `UInt8`→`Int32`, `Float64`→`Float64`). Non-empty means the device's instruction is
   used; then confirm it in the generated code of a one-block kernel (the instruction is
   present, there are no function calls other than exception reporting, and no stack
   memory). Empty means software. Compare with what `draft_pr.md` says your device should
   report, and say so if it differs.
4. **Benchmark with the script of the repository, unchanged**, so that numbers compare
   across devices:

   ```
   julia examples/tensor_matmul_benchmark.jl "using CUDA; CUDABackend()" [n]
   ```

   The first argument is an expression that gives the backend (`CPU()` without it), `n` the
   matrix size (default 4096, 1024 on the CPU). It checks every kernel against an exact
   product before timing it, and prints the device, whether its MXU instructions are used,
   and a markdown table in GFLOP/s: the existing kernels of `examples/matmul.jl` and
   `examples/performant_matmul.jl`, `LinearAlgebra.mul!` (the vendor library where the
   backend package has a routine for the element types, a generic kernel otherwise: say
   which it is on your backend, from the package's source), and the MXU kernel with default
   blocks, with the best of a few factors, and in software. Report the output as printed.
   It goes into your device's column under "Benchmark across devices" in `draft_pr.md`. Run
   it on a quiet machine. If the best factor is the largest of the list, also try larger
   ones by hand and report them separately.

If something fails, report the failure with its output before trying to fix it.

## What to do on your hardware

Check `draft_pr.md` ("Hardware support") for the current status of your device first.

### NVIDIA GPUs with tensor cores, any generation other than Ampere / Ada

Wired through `mma.sync`, selected by compute capability. Never run on anything but sm_89.

- **Turing (RTX 20xx, T4; capability 7.5):** smaller shapes (16×8×8, and 8×8×16 for
  integers) and fewer element types. Wired, not run. Run task 1. Per thread, a one-block
  16×8×8 kernel should have 6 global loads, 4 global stores and 1 `mma.sync` in the PTX.
- **Volta (V100; capability 7.0):** wired, with the `m8n8k4` instruction of `Float16`s
  (accumulators `Float16` or `Float32`), of which a warp computes four: the blocks are
  32×8×4, and it is the only shape `mxu_shapes` reports there. Its correctness was tested
  on sm_89 only, which also executes that instruction (and reports the shape last). Per
  thread, a one-block kernel should have 8 global loads, 8 global stores and 1 `mma.sync`.
  Run task 1; whether a Volta computes the same, and its speed, are unknown and wanted.
- **GTX 16xx and other capability-7.5 devices without tensor cores (T400 to T2000, MX450
  and the like):** the glue selects the software path for them by the device name: at 7.5,
  only a name with `RTX` or the word `T4` gets the instructions. Tested with sample names
  only; no such device was run. Report the device name CUDA gives, what `mxu_shapes`
  returns (expected: `()`), and the benchmark. If you can, also measure the instruction
  path on such a card (see how the tests construct a configuration for a specific shape)
  to settle whether it executes it and how fast.
- **Hopper (H100; 9.0) and Blackwell (B200; 10.0):** run task 1 through the `mma.sync`
  path first: 16×8×16 by default, 12 global loads / 4 global stores / 1 `mma.sync` per
  thread for a one-block kernel, and 32 / 32 / 8 for `factor = (2, 4)`. Larger matrices
  than 4096 are worth trying. Then task 2 below.

The store counts are those of the block. CUDA.jl 6.6.0 reports exceptions inline instead
of calling: with it the PTX has 8 more global stores per kernel and no call.

`mxu_shapes(CUDABackend(), Float16, Float32)` is `((16, 8, 16), (16, 8, 8), (32, 8, 4))`
from capability 8.0 on, `((16, 8, 8), (32, 8, 4))` at 7.5 and `((32, 8, 4),)` at 7.0.

Known pitfall on NVIDIA: `ptxas` miscompiles `zext(mul.hi.u32(x, c)) - y` at -O1 and above
when the low 32 bits of the run-time 64-bit `y` are zero (result off by -2^32, seen as
`CUDA_ERROR_ILLEGAL_ADDRESS`). The test kernels avoid the pattern; if you see an illegal
address in new code, suspect this before your own logic.

#### Task 2 for Hopper and Blackwell: `wgmma` and `tcgen05`

The versions are collected in [NVIDIA design briefs](nvidia_design.md).

- [brief_blackwell_v1.md](nvidia_design.md#brief-blackwell-v1): the open question. What collides with the abstraction, and you
  propose how it could fit.
- [brief_blackwell_v2.md](nvidia_design.md#brief-blackwell-v2): a proposed design (an MXU of 128 work-items, staging in shared
  memory, deferred waits, `mxu_sync`), rejected because of complexity and kept for reference.
- [brief_blackwell_v3.md](nvidia_design.md#brief-blackwell-v3): a simpler design that keeps the five functions (the multiply
  staging and waiting internally).
- [brief_blackwell_v5.md](nvidia_design.md#brief-blackwell-v5): one coarse call, `mxu_muladd!`, as the portable
  interface (from [proposal_nvidia_mxu_abstraction.md](nvidia_design.md#proposal-nvidia-mxu-abstraction)). There is no v4.

### AMD GPUs

The AMD glue (`ext/AMDGPUExt.jl`: WMMA through AMDGPU.jl's `WMMA_RDNA3` module, MFMA
through LLVM's intrinsics) has **never been run on any AMD GPU**. It was only compiled for
the targets without hardware (gfx1100, gfx90a, gfx942), and checked for one matrix
instruction per kernel in the assembly. The host side, which reads the architecture and
the wavefront size of the device to choose, was not executed either.

- **RDNA 3 (Radeon RX 7000, gfx11xx):** wired for `Float16`→`Float32` and
  `BFloat16`→`Float32` (16×16×16, wave32). Run task 1. This is the first real run, so
  expect that something may be wrong: check results against the CPU for matrices that are
  and are not multiples of the block, report `mxu_width` and the wave size the device
  uses, and confirm `v_wmma_...` in the generated code (AMDGPU.jl's code reflection).
  If the results are wrong, the element layout in the registers is the first suspect:
  compare against AMDGPU.jl's own WMMA tests and load/store helpers.
- **Instinct MI200 and MI300 (CDNA 2 and 3: gfx90a, gfx94x):** wired, compiled only, with
  the MFMA instructions on wavefronts of 64: `Float16`→`Float32` and `BFloat16`→`Float32`
  (16×16×16) and `Float32`→`Float32` (16×16×4). Run task 1 as for RDNA 3, and confirm
  `v_mfma_...` in the generated code. The layout was taken from AMD's matrix instruction
  calculator and never checked on hardware. Not wired there: `Int8` (the two series have
  different instructions for it), `Float64`, and the other shapes.
- **Instinct MI100 (gfx908) and RDNA 4 (Radeon RX 9000, gfx12xx):** not wired, software:
  `mxu_shapes` should be empty. Both have matrix instructions that LLVM can emit (MFMA,
  with another `BFloat16` instruction on the MI100; WMMA with other registers than RDNA 3
  on RDNA 4, see AMDGPU.jl's `WMMA_RDNA4`). Run task 1. To wire one: multiply one block by
  hand against a CPU reference, and only then propose the table entry; for RDNA 4 the
  configuration type has to tell it from RDNA 3 (`draft_pr.md`, "Wired instructions").
- Same inlining rule as on NVIDIA (see "Constraints"): check the generated code for calls
  and stack memory after touching the glue, and benchmark.

### Intel GPUs (Arc, Data Center Flex and Max) and integrated graphics

Not wired: an MXU kernel runs the software path through oneAPI.jl or OpenCL.jl, and that
has never been run either. Run task 1 on your backend; `mxu_shapes` should be empty.
The benchmark's software rows and the vendor row (`mul!`, oneMKL where the package has it)
are what is wanted.

Reaching the matrix unit of Arc-class GPUs (XMX) is a larger piece of work outside this
repository, described in [opencl_issue.md](opencl.md#opencl-issue): SPIR-V cooperative matrices, which Julia
cannot emit yet. If you are asked to investigate it, the first step there is one block
multiplied correctly by a hand-written kernel against a CPU reference, and an answer to
how Julia can carry an opaque matrix value. Do not start on it unprompted.

### Apple GPUs (Metal)

Not wired: an MXU kernel runs the software path through Metal.jl, never run. Metal has no
`Float64`. Run task 1 with `MetalBackend()`; report what fails for lack of `Float64` or
other reasons separately from MXU failures.

Apple GPUs have two matrix interfaces:

- **SIMD-group matrices, since the M1 (Apple7):** 8×8 matrices held by a SIMD-group of 32
  threads, with load, store and multiply-accumulate. Metal.jl's main branch already has
  them for `Float16`, `Float32` and `BFloat16`. [coop_brief.md](api_design.md#coop-brief) and
  `metal_integration.md` describe how an adapter could look. It has not been written,
  because two things have to be known first; if you have a Mac, these two experiments
  are what we want most:
  1. *Is it faster?* A plain Metal.jl kernel that multiplies two matrices with
     SIMD-group matrices (blocks fully inside the matrices are enough), against the same
     product by `examples/performant_matmul.jl` and by Metal's own matrix multiply, for
     `Float32` and `Float16`, on the chip you have. If it is not faster, the adapter is
     not worth writing for that chip.
  2. *Is there a barrier for one SIMD-group?* A block at the edge of a matrix has to go
     through threadgroup memory, by one SIMD-group while its neighbours do something
     else. Find out whether Metal.jl can emit a barrier of SIMD-group scope that is
     independent of the other SIMD-groups of the threadgroup, and show it working (two
     SIMD-groups of one threadgroup, only one of which passes the barrier). Also try
     whether a SIMD-group matrix can be built element by element instead, which would
     need no threadgroup memory.
- **"Neural Accelerators" of the M5 and A19:** reached in Metal shaders through Metal 4
  tensor operations (`matmul2d` of Metal Performance Primitives). Metal.jl's main branch
  has a kernel that uses `matmul2d`. If you are on such a machine: run it, and report its
  speed against experiment 1 on the same chip.

### CPUs

The CPU backend is PoCL; every MXU kernel runs the software path there. Run task 1 with
`CPU()` (benchmark default `n = 1024`), and report the CPU model and thread count. A CPU
with a matrix unit (Intel AMX, Arm SME) is still expected to run in software: PoCL cannot
emit those instructions ([opencl_issue.md](opencl.md#opencl-issue)). The numbers are wanted as the software
baseline on that CPU.

## Constraints from the owner

- The minimum of code; nothing existing substantially altered; no behaviour or cost change
  for kernels that don't use MXUs. `lib/KernelInterface` stays untouched.
- Code abstract and short, in the style of the surrounding KernelAbstractions code; no
  repetition (generate variants by metaprogramming, extend tables).
- Defaults follow what the hardware requires. No tuning choices hidden in defaults: tuning
  is an explicit argument such as `factor`.
- Misuse should be an error where it can be detected without cost.
- No performance numbers in the manual or example comments; they go in the PR text.
- Formatting by Runic. CI runs Julia 1.10 and 1.13.
- Force-inline every closure in device code (`@inline` inside the closure, or at the call
  site). A missed one once made the kernel 25-150× slower with all tests passing: always
  check the generated code for calls and stack memory, and benchmark after touching device
  code.
- Nothing is claimed as supported that was not run. Say "compiled only", "run on <device>
  only" or "unverified" where that is the truth.

## What to report

- The device (model, architecture or compute capability, driver), the backend package and
  its version, the Julia versions.
- Task 1: pass / fail counts per Julia version and backend, what `mxu_shapes` returns, the
  evidence from the generated code, the benchmark output as printed, and anything that
  differs from what `draft_pr.md` says for your device.
- Task 2, if you had one: the verified facts with sources, the proposed fit, what you
  prototyped, its measurements next to the existing path, and what could not be verified.
- Any change you made to the tree, as a patch, with the reason.
- State plainly what was not run.
