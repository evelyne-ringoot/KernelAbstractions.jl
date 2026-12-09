# Portable tensor cores: matrix-multiply units (MXUs) in kernels

## Summary

This adds a small set of functions with which a kernel multiplies blocks of matrices on the
matrix-multiply hardware of a GPU (NVIDIA's tensor cores, AMD's WMMA and MFMA instructions), and in
software on every other device, so that one kernel runs on all backends.

- `mxu_config(backend, TA, TC; factor, shape)` chooses on the host how blocks of `TA` values
  are multiplied into a block of `TC` values: with the instructions of the device if it has
  some for these types, otherwise in software. The result is an `MXUConfig`, a singleton
  whose type carries everything, which is passed to the kernel as an argument.
- In the kernel: `mxu_blocks` (the blocks of `C` that an MXU computes) and
  `mxu_muladd!` (the product for one of them, added to `C`); the five functions that it is
  made of, `mxu_load_a`, `mxu_load_b`, `mxu_fill`, `mxu_muladd`, `mxu_store!`; `mxu_copyto!`
  / `mxu_localmem` for blocks in shared memory; below them `mxu_shape`, `mxu_width`,
  `mxu_index`, `mxu_count`.
- `mxu_shapes(backend, TA, TC)`: the shapes of the instructions of the active device, which
  is also what a backend implements.

These 15 names are `public` (Julia 1.11 and later), none is exported. Backends access the
matrices with the internal `mxu_get` / `mxu_set!`, documented next to `MXULaunch`. An MXU is `mxu_width(cfg)`
consecutive work-items of a workgroup (a warp on NVIDIA GPUs), which hold the blocks together.

## Usage

```julia
using KernelAbstractions
using KernelAbstractions: mxu_config, mxu_shape, mxu_blocks, mxu_fill, mxu_load_a, mxu_load_b,
    mxu_muladd, mxu_store!

# `C = A * B`: the MXUs of the launch share the blocks of `C`
@kernel function matmul!(C, @Const(A), @Const(B), cfg)
    @uniform for (i, j) in mxu_blocks(cfg, C)
        c = mxu_fill(cfg, 0)
        for k in 1:mxu_shape(cfg)[3]:size(A, 2)
            c = mxu_muladd(cfg, mxu_load_a(cfg, A, i, k), mxu_load_b(cfg, B, k, j), c)
        end
        mxu_store!(cfg, C, i, j, c)
    end
end

cfg = mxu_config(backend, Float16, Float32)                    # blocks of one instruction
cfg = mxu_config(backend, Float16, Float32; factor = (2, 4))   # blocks of 2×4 instructions
matmul!(backend)(C, A, B, cfg; ndrange = length(C))
```

The shortest form is one call per block: `mxu_muladd!(cfg, C, A, B, i, j)` is the loop
over `k` above, and adds its product to the block of `C` (`C += A * B`). It is a generic
method made of the five functions (15 lines of code with the wrapper of `C` through which
the stores add, so no backend changes); the five functions are the lower level.

```julia
@kernel function muladd!(C, @Const(A), @Const(B), cfg)
    @uniform for (i, j) in mxu_blocks(cfg, C)
        mxu_muladd!(cfg, C, A, B, i, j)
    end
end
```

Per thread it has the loads, stores and `mma.sync` of the loop written by hand, plus the
loads of its elements of `C` (PTX, 16×8×16: 16 / 12 / 1 against 12 / 12 / 1; with
`factor = (2, 4)`: 64 / 40 / 8 against 32 / 40 / 8; no call, no local memory). Speed on the
RTX 4060 Laptop, 4096², `Float16` → `Float32`, one run of 2026-12-07 that was not
interleaved, by hand vs `mxu_muladd!`, GFLOP/s: 3 674 vs 3 704 by default, 7 256 vs 9 666
with `factor = (2, 4)`, 12 115 vs 11 250 with `(4, 8)`: no difference shown beyond the
noise of that run.

### Sizes that don't fit

- **Matrices of any size; the user pads nothing.** `mxu_blocks` cuts `C` into `M×N` blocks,
  rounded up, and the kernel steps through the inner dimension by `K`. A load gives zero for
  an element beyond its matrix, without reading memory; a store skips the elements beyond
  `C`. The result is exact: beyond the inner dimension both operands are zero, and what is
  computed for rows and columns beyond `C` (a `NaN` from `0 * Inf`, for example) is never
  stored. Nothing in the MXU functions checks that `A`, `B` and `C` fit each other: missing
  elements count as zeros, and only the blocks of `C` are computed. The host functions of
  the examples assert the sizes.
- **Work-items that aren't whole MXUs.** The launch pads every workgroup to a multiple of
  `mxu_width(cfg)` work-items, and warns once if that changes a size that was asked for.
  The padding work-items take part in the MXU functions (`@uniform` statements), but are
  never valid for `@index`, so the other statements don't run on them. An MXU with no block
  left computes nothing. Within a workgroup, `mxu_blocks` gives all MXUs equally many
  blocks, so that they reach the same `@synchronize`s: the surplus ones lie beyond the
  columns of `C`, in rows that exist. Nothing of them is stored, and `B` is read as zeros
  there, but the elements of `A` for these rows are loaded: wasted loads, at most one block
  per MXU and launch.

### Shared memory

With the blocks of `A` and `C` in the shared memory of the
workgroup, where every MXU of the workgroup has its own (`examples/tensor_matmul_shared.jl`):

```julia
@kernel function matmul_shared!(C, @Const(A), @Const(B), cfg)
    @uniform M, N, K = mxu_shape(cfg)
    # shared memory for a block of `A` and one of `C` per MXU of the workgroup, for which
    # the size of the workgroups has to be static
    @uniform mxus = cld(prod(@groupsize()), mxu_width(cfg))
    as = @localmem eltype(A) (M, K, mxus)
    results = @localmem eltype(C) (M, N, mxus)
    @uniform a, result = mxu_localmem(cfg, as), mxu_localmem(cfg, results)   # those of this MXU
    for (i, j) in mxu_blocks(cfg, C)
        @uniform c = mxu_fill(cfg, 0)
        for k in 1:K:size(A, 2)
            @uniform mxu_copyto!(cfg, a, A, i, k)        # the work-items copy a block of `A`
            @synchronize()
            @uniform c = mxu_muladd(cfg, mxu_load_a(cfg, a, 1, 1), mxu_load_b(cfg, B, k, j), c)
            @synchronize()
        end
        @uniform mxu_store!(cfg, result, 1, 1, c)
        @synchronize()
        @uniform mxu_copyto!(cfg, C, i, j, result)       # and copy the block of `C` back
        @synchronize()
    end
end

matmul_shared!(backend, 4 * mxu_width(cfg))(C, A, B, cfg; ndrange)   # workgroups of 4 MXUs
```

How several MXUs (warps) of a workgroup stage through shared memory:

- The `@localmem` arrays get a third dimension, a matrix per MXU of the workgroup, and
  `mxu_localmem(cfg, as)` is the view of the calling MXU's matrix. The other functions take
  it like any matrix, so nothing else changes in the kernel, and a workgroup of one MXU is
  the same kernel with one matrix.
- `@localmem` needs the number of MXUs at compile time, which `@groupsize()` gives for a
  static workgroup size. With a dynamic one the kernel doesn't compile (an `InvalidIRError`
  at the launch, not a tailored message: a message of its own would take a check in
  `@localmem`, which is not MXU code). Fewer matrices than MXUs is a `BoundsError` in the
  kernel (seen on PoCL and CUDA; not in the test suite, as not every backend reports
  exceptions of kernels).
- `mxu_copyto!` has the work-items of the MXU copy a block, each a share. MXUs that copy
  the same block to a common matrix each copy all of it.
- All work-items of a workgroup have to reach the same `@synchronize`s, which is why
  `mxu_blocks` gives the MXUs of a workgroup equally many blocks (see "Sizes that don't
  fit").

`mxu_blocks` and `mxu_copyto!` are thin helpers over `mxu_index` / `mxu_count` and
`mxu_get` / `mxu_set!`, which stay available: without them the first kernel needs the block
arithmetic (`(mxu_index(cfg) - 1):mxu_count(cfg):(rows * cols - 1)`, zero-based offsets) and
the second the place of a work-item in its padded workgroup.

### The shape of the blocks: two ways

- By default the blocks have the shape that one instruction of the device multiplies, which
  is what the hardware requires: `(16, 8, 16)` on NVIDIA's tensor cores (`(16, 8, 8)` on
  sm_75, `(32, 8, 4)` on sm_70), `(16, 16, 16)` on RDNA 3 and on the Instinct MI200 and
  MI300. In software nothing requires a shape, and it is
  `(32, 32, 16)`, the fastest of the shapes measured on the GPU and the CPU here.
- `factor = (2, 4)` makes the blocks 2 instructions high and 4 wide (a third entry: deep,
  along `K`). The instructions of a block share its operands, which is faster, but which
  factor is fastest depends on the device, so the caller passes it. `shape = (M, N, K)` gives
  any shape instead. Giving both is an `ArgumentError`.

Measured on an RTX 4060 Laptop GPU (sm_89) on 2026-12-03, 4096×4096 `Float16` matrices into
`Float32`, best of 10 interleaved rounds (for a later session and other devices, see
"Benchmark across devices"):

| blocks | GFLOP/s | relative to the `wmma` control |
| --- | --- | --- |
| default, `(16, 8, 16)` | 3 998 | 0.54 |
| `factor = (1, 2)`, `(16, 16, 16)` | 5 255 | 0.71 |
| `factor = (2, 4)`, `(32, 32, 16)` | 10 431 | 1.40 |
| `shape = (48, 48, 16)` | 13 731 | 1.85 |
| `factor = (4, 4)`, `(64, 32, 16)` | 13 738 | 1.85 |
| `factor = (4, 8)`, `(64, 64, 16)` | 16 676 | 2.24 |
| `factor = (2, 4, 2)`, `(32, 32, 32)` | 10 328 | 1.39 |
| `factor = (4, 8, 2)`, `(64, 64, 32)` | 10 684 | 1.44 |
| control: 2×4 instructions composed by hand | 10 378 | 1.40 |
| control: CUDA.jl's `WMMA` (16×16×16, whole blocks only) | 7 434 | 1.00 |

An earlier state of this branch hardcoded `(32, 32, 16)` as the default on CUDA. The default
is now the instruction's own shape, which is about 2.6 times slower on this GPU unless the
caller passes a factor.

## How it works

1. **Configuration on the host.** `mxu_config` asks the backend for the shapes of its
   instructions (`mxu_shapes`, empty by default) and returns
   `MXUConfig{M, N, K, TA, TC, Width, Instruction}()`. `Instruction` is `Nothing` (software),
   or the type of the `MXUConfig` of an instruction, in parts of which the blocks are
   multiplied: the first instruction whose shape divides the block, else the first. Everything is a type parameter, so in the kernel it is a compile-time constant.
2. **Launch in whole MXUs.** A kernel that has an `MXUConfig` among its arguments is launched
   with an `MXULaunch`: on a 1-D grid, with the padding of "Sizes that don't fit", always
   with the bounds check. Other kernels are launched as before. The warning for a padded
   workgroup size that was asked for (static or at the launch) is given once per kernel and
   size, with the size asked for, the padded one and what to pass instead (a multiple of
   `mxu_width(cfg)`). No warning: without a requested size, for a
   whole number of MXUs of any shape (a `(16, 2)` workgroup holds the same 32 work-items
   as a 1-D one, and `@index` and `@groupsize` still see `(16, 2)`), and for kernels without
   a configuration. The check is one remainder per MXU launch, on the host.
3. **`@uniform` statements.** `@kernel` guards ordinary statements with the bounds check, and
   runs `@uniform` statements on all work-items. The MXU functions are called there, so that
   every work-item of an MXU takes part.
4. **Blocks in registers.** `mxu_load_a` / `mxu_load_b` have every work-item load the
   elements that the instruction expects it to hold; `mxu_fill` makes the accumulator;
   `mxu_muladd` is the instruction; `mxu_store!` has every work-item store its elements.
   `mxu_index` / `mxu_count` tell an MXU which blocks are its own.
5. **Any shape, in parts.** A block of another shape than the instruction's is multiplied in
   parts of that shape (`cld(M, m) × cld(N, n) × cld(K, k)` of them); a part that sticks out
   of its block reads zeros there and stores nothing (`MXUBlock`).
6. **Software.** Plain Julia compiled into the kernel: no instruction, library, shared memory
   or communication between work-items. The work-items of an MXU hold the block of `C` as a
   grid of equal rectangles, one each (8×4 for 32×32 on 32 work-items). For each of the `K`
   terms a work-item loads the `m` elements of `A` and the `n` of `B` that its rectangle
   takes and adds their outer product: `m + n` loads per `m * n` multiply-adds.

## `@uniform`: what it does, why it is required, what is checked

A kernel with the bounds check executes an ordinary statement only on the work-items inside
the `ndrange`. A tensor-core instruction is executed by a whole warp, and the software path
has every work-item hold a piece of the block, so the MXU functions must run on all
work-items of an MXU, also on those outside the `ndrange` and on the padding. `@uniform`
statements are the ones that do. `@kernel` checks at macro expansion what it can see:

- an MXU call in a statement that is not a `@uniform` one executed by all work-items is an
  error (direct, module-qualified, in a condition, in a `@uniform` nested in an ordinary
  statement). Allowed: `@uniform`, `x = @uniform ...`, `@private x = ...`, and `@uniform`
  directly in control flow that contains a `@synchronize`;
- an MXU call in a kernel with `unsafe_indices = true` is an error: without the bounds check
  all its statements would run on the padding. `@kernel` doesn't see the calls in the
  functions that a kernel calls, and the launch pads for any `MXUConfig` among the
  arguments, so launching a kernel that was defined with `unsafe_indices = true` with a
  configuration is an `ArgumentError` at the launch as well (it says to define the kernel
  without `unsafe_indices = true`). Before, such a kernel ran its statements on the padding
  silently: seen on PoCL as indices that were processed twice. The launch knows it from a
  method that `@kernel` adds to the function of such a kernel, like the one for
  collectives, and with its granularity: see "Limitations";
- the first argument of an MXU call must be an argument of the kernel, as the launch pads for
  the `MXUConfig` among the arguments. A configuration hidden in a tuple or a global made the
  launch silently unpadded.

Other misuse that is now an error:

- `mxu_config` with a non-positive `shape` or `factor`, more than 3 entries in `factor`, both
  `factor` and `shape`, or a `TC` whose sums and products aren't `TC` values (`Bool`):
  `ArgumentError`;
- launching with a configuration whose instruction the active device doesn't have (made for
  another backend, another device, or by hand): `ArgumentError` at the launch. One rule: a
  configuration is launched if it is a software one (these run anywhere), or what
  `mxu_config` gives for this backend and device;
- swapped `a` and `b` in `mxu_muladd`: no method in software (the blocks are tagged with a
  `Val`, which costs nothing: the PTX is unchanged). The registers of an instruction are not
  tagged, so it stays undetected where both operands take the same registers (`Float64`,
  and m8n8k16 for integers);
- an array that isn't a matrix: no method of `mxu_get` / `mxu_set!`;
- `@groupreduce` / `@groupscan` with workgroups that aren't whole MXUs: `ArgumentError`.

## Where the elements are read from

From whatever matrix is passed: global memory for an argument of the kernel, shared memory
for a `@localmem` array. The accumulator `c` lives in registers (4 `Float32` per thread and
instruction on NVIDIA). Which thread holds which element is prescribed by the instruction,
so values that work-items already hold have to go through memory: `mxu_copyto!` (or any
write to a `@localmem` in `@uniform` statements), `@synchronize`, then `mxu_load_*` from it;
the same back with `mxu_store!`. In software `mxu_load_*` copies nothing: the block refers to
the matrix, which is read at `mxu_muladd`. Staging in shared memory is tested for every
configuration, with workgroups of one and of several MXUs. Staging is not a speed-up: an
earlier version of the example ran at 1.0× of the global-memory kernel on the tensor cores
with default blocks, 0.65× with `factor = (2, 4)` and 0.96× in software. The final example
also stages the block of `C`. With 2048×2048 matrices and default blocks:

| MXUs per workgroup | 1 | 2 | 4 | 8 | global-memory kernel |
| --- | --- | --- | --- | --- | --- |
| GFLOP/s | 1 788 | 2 319 | 2 274 | 2 009 | 3 811 |

(1 627 for one MXU per workgroup before `mxu_copyto!` copied per MXU.)

Per thread the staged kernel has 9 `ld.shared`, 5 `st.shared`, 5 `ld.global`, 1 `st.global`
and 1 `mma.sync`, no local memory, and no calls other than for exceptions, with 1 MXU per
workgroup and with 4.

## Hardware support

### Overview

**Hardware MXUs** (`mxu_shapes` reports instructions and the MXU functions use them):

- NVIDIA, with the `mma.sync` instructions of a warp (CUDA.jl):
  - Volta (compute capability 7.0): wired. Its instruction (m8n8k4) also executes on sm_89,
    where its correctness was tested; never run on a Volta.
  - Turing (7.5): wired, not run. The devices of 7.5 without tensor cores are told by their
    name and compute in software (below).
  - Ampere and Ada (8.0 to 8.9): wired, run on sm_89 only (RTX 4060 Laptop).
  - Hopper and Blackwell (9.0 and 10.0): wired through the same `mma.sync`, not run; their
    own `wgmma` and `tcgen05` are not wired.
- AMD (AMDGPU.jl):
  - RDNA 3 (gfx11xx): WMMA, wired, compiled only.
  - Instinct MI200 and MI300 (CDNA 2 and 3: gfx90a, gfx94x): MFMA, wired, compiled only.
  - Not in this group, and in software: RDNA 4, whose WMMA takes other registers under
    what is the same configuration type for this PR, and the Instinct MI100 (CDNA 1), which
    lacks one of the instructions used (see "Wired instructions").

**The software path** on every other device: ordinary arithmetic of the work-items,
compiled into the kernel, and not the matrix unit of the device ("How it works", 6).
`mxu_config` announces it once per backend and pair of element types, with an `@info`
message.

- *Devices that rely on OpenCL / SPIR-V and have hardware that could fit:* Intel GPUs with
  XMX (oneAPI.jl, OpenCL.jl); Intel CPUs with AMX, and Apple and Arm CPUs with SME (PoCL).
- *No matrix unit:* NVIDIA GPUs before Volta, and those of compute capability 7.5 whose
  name tells that they have no tensor cores (GTX 16xx, T400 to T2000); AMD GPUs before
  RDNA 3; Intel integrated Xe-LP GPUs; CPUs without AMX or SME.
- *Apple GPUs:* since the M1 they have matrix instructions for a SIMD-group of 32 threads
  (8×8 matrices: load, store, multiply-accumulate), which the main branch of Metal.jl has
  for `Float16`, `Float32` and `BFloat16`; those of the M5 and A19 also have "Neural
  Accelerators", reached through `matmul2d` of Metal 4. Not wired: an adapter for Metal.jl
  looks feasible and needs someone with a Mac; whether the SIMD-group matrices are faster
  than a plain kernel there is unknown.

On OpenCL, SPIR-V and PoCL: OpenCL is the standard for kernels on parallel devices that
these backends target, SPIR-V is the format in which a kernel is handed to the driver, and
PoCL is the OpenCL implementation behind `CPU()`, the CPU backend of KernelAbstractions.
The devices of the first sub-group compute in software today because no SPIR-V-based
backend can emit a matrix instruction yet. Three things would change that:
`cl_khr_cooperative_matrix`, which was merged into the OpenCL documentation on 2026-12-01
and is not final; Julia wrappers for its matrix type and operations; and support in the
drivers, PoCL among them. See "Integration with the current PoCL CPU backend", "Intel GPUs
and CPU matrix units: the OpenCL / SPIR-V route", and [opencl_issue.md](opencl.md#opencl-issue) for the detail.

### Which devices have a hardware MXU

Split by the hardware, not by what this PR supports. Phone and embedded GPUs are explicitly
out of scope. "Wired" means that `mxu_shapes`
reports instructions and the MXU functions use them; every other device runs the same
kernels in software.

Devices with a matrix-multiply unit:

| devices | unit | in this PR | run |
| --- | --- | --- | --- |
| NVIDIA, compute capability 7.5 (RTX 20xx, T4) | tensor cores, `mma.sync` | wired | no |
| NVIDIA, 8.0 to 8.9 (Ampere, Ada) | tensor cores, `mma.sync` | wired | sm_89 only (RTX 4060 Laptop) |
| NVIDIA, 9.0 and 10.0 (Hopper, Blackwell: H100, B200) | tensor cores, `mma.sync`, and `wgmma` / `tcgen05` | `mma.sync` wired; `wgmma`, `tcgen05` not | no |
| NVIDIA, 7.0 (Volta) | tensor cores, `wmma` and `mma.sync` m8n8k4 | `mma.sync` wired | no (the instruction: on sm_89) |
| AMD RDNA 3 (gfx11xx) | WMMA instructions | wired, compiled only | no |
| AMD RDNA 4 (gfx12xx) | WMMA instructions, in other registers than on RDNA 3 | not wired: software | no |
| AMD Instinct MI200 and MI300 (CDNA 2 and 3: gfx90a, gfx94x) | "matrix cores", MFMA instructions | wired, compiled only | no |
| AMD Instinct MI100 (CDNA 1: gfx908) | "matrix cores", MFMA instructions | not wired: software | no |
| Intel Arc, Data Center GPU Flex and Max (Xe-HPG, Xe-HPC) | XMX | not wired: software | no |
| Intel Xeon from the 4th generation (Sapphire Rapids) | AMX (tiles and `TMUL`; `Int8`, BF16), a CPU unit of one thread | not wired: software | no |
| Apple M4 | SME (matrix mode of the CPU) | not wired: software | no |
| Apple GPUs since the M1 | SIMD-group matrices (8×8, held by a SIMD-group of 32 threads: load, store, multiply-accumulate), in Metal.jl's main branch for `Float16`, `Float32` and `BFloat16` | not wired: software | no |
| Apple GPUs of the M5 and A19, in addition | "Neural Accelerators" in each GPU core, used in Metal shaders through the tensor operations of Metal 4 (`matmul2d` of Metal Performance Primitives) | not wired: software | no |

Devices without one, on which the MXU functions can only compute in software:

| devices | note | run |
| --- | --- | --- |
| CPUs without AMX or SME | among them the Core i7-14650HX used here (Intel lists AMX for Xeon processors) | PoCL on that CPU |
| NVIDIA GPUs before Volta | no `wmma` / `mma` before sm_70 | no |
| NVIDIA, 7.5 without tensor cores (GTX 16xx, T400 to T2000) | told from those with tensor cores by the name of the device, see below | no |
| AMD GPUs before RDNA 3 | AMD introduces WMMA with RDNA 3 | no |
| Intel integrated Xe-LP graphics | no XMX | no |

Sources (read on 2026-12-07): NVIDIA, PTX ISA, "Warp-level matrix instructions", and "CUDA
GPU Compute Capability" (developer.nvidia.com/cuda/gpus) for the products of 7.5; AMD
GPUOpen, "How to accelerate AI applications on RDNA 3 using WMMA"; AMD ROCm documentation,
"AMD Instinct MI300 Series microarchitecture"; for MFMA, LLVM's AMDGPU back-end
(`IntrinsicsAMDGPU.td`, `VOP3PInstructions.td`, `GCNProcessors.td` on `main`) and AMD's
matrix instruction calculator (ROCm/amd_matrix_instruction_calculator); for RDNA 4, the
same LLVM files and the `WMMA_RDNA4` module of AMDGPU.jl 2.11.0; Intel, oneAPI GPU Optimization Guide ("Intel
Xe GPU Architecture", "Boost Matrix Multiplication Performance with Intel Xe Matrix
Extensions") and "What Is Intel AMX?"; for the M4, "Hello SME!" (arXiv:2409.18779); for the GPUs of the M5 and A19, Apple, WWDC26
session 330, "Optimize custom machine learning operations with Metal tensors", and Apple
Machine Learning Research, "Exploring LLMs with MLX and the Neural Accelerators in the M5
GPU". Not looked up: Arm SME on cores other than Apple's.

### Wired instructions

| elements of `A`, `B` → `C` | NVIDIA `mma.sync` (CUDA.jl, `ext/CUDACoreExt.jl`) | AMD RDNA 3, wave32 (AMDGPU.jl, `ext/AMDGPUExt.jl`) | AMD Instinct MI200 and MI300, wave64 (the same extension) |
| --- | --- | --- | --- |
| `Float16` → `Float32` | sm_70: m8n8k4, as blocks of 32×8×4; sm_75: m16n8k8; sm_80: m16n8k16 (default) | `v_wmma_f32_16x16x16_f16` | `v_mfma_f32_16x16x16f16` |
| `Float16` → `Float16` | sm_70: m8n8k4, as blocks of 32×8×4; sm_75: m16n8k8; sm_80: m16n8k16 (default) | | |
| `BFloat16` → `Float32` | sm_80: m16n8k16 (default), m16n8k8 | `v_wmma_f32_16x16x16_bf16` | `v_mfma_f32_16x16x16bf16_1k` |
| `Float32` → `Float32` | | | `v_mfma_f32_16x16x4f32` |
| `Float64` → `Float64` | sm_80: m8n8k4 | | |
| `Int8` → `Int32`, `UInt8` → `Int32` | sm_75: m8n8k16; sm_80: m16n8k32 (default), m16n8k16 | | |

- All NVIDIA variants come from one table in `ext/CUDACoreExt.jl` (element types, name in
  the instruction, register types, shapes with their minimum compute capability); the
  positions of the elements in the registers are one formula for all of them, and a second
  one for m8n8k4 of `Float16`.
- **Verified:** every NVIDIA row was run on an RTX 4060 Laptop GPU (sm_89) against exact CPU
  products, through the whole test suite. The integer instructions are used without
  `.satfinite`, so the accumulators wrap around like Julia's `Int32` (checked past
  `typemax(Int32)`). The sm_75 subset is the same code with shorter lists, but no sm_75
  device was run. The AMD rows were **only compiled** offline for gfx1100 (one WMMA
  instruction each in the assembly); nothing was ever run on an AMD GPU.
- `BFloat16` is the type of BFloat16s.jl (`Core.BFloat16` on Julia 1.11 and later), which
  CUDACore and AMDGPU already depend on: the extensions take it from them, and
  KernelAbstractions gains no dependency. In software it is a type like any other, once
  BFloat16s.jl is loaded for its arithmetic; the tests run both if the package is loaded.
- **Available in hardware, deliberately not wired:**
  - TF32 (`Float32` operands, sm_80): the instruction only uses 19 of the 32 bits of an
    operand. Mapping `Float32` to it would silently lose precision, so `Float32` matrices
    are multiplied in software.
  - Mixed `Int8` × `UInt8` operands, 4-bit and 1-bit integers, FP8 / FP6 / FP4 (sm_89,
    sm_120): `mxu_config` takes one element type for `A` and `B`, and Julia has no such types.
  - `.satfinite` (saturating integer accumulators): not Julia's arithmetic.
  - `Float64` in m16n8k4 / k8 / k16 (sm_90): needs sm_90 to run.
- **Volta (sm_70)** has `mma.sync` m8n8k4 for `Float16` (accumulators `Float16` or
  `Float32`), besides `wmma`. PTX ISA, "Matrix Fragments for mma.m8n8k4 with .f16 floating
  point type": "A warp executing mma.m8n8k4 with .f16 floating point type will compute 4
  MMA operations of shape .m8n8k4", the `q`-th of them with the threads `4q` to `4q + 3`
  of either half of the warp; a thread holds a row of `A` (4 elements), a column of `B`
  (4), and of `C` a row (8 `Float16`) or 2×4 elements (8 `Float32`). The MXU block of this
  instruction is therefore **32×8×4**: product `q` computes the rows `8q` to `8q + 7` of
  the block of `C` from the same rows of the block of `A` and the whole 4×8 block of `B`,
  which each of the four groups of threads holds. Thread `16h + 4q + t` holds row
  `8q + 4h + t` of `A` and of `C`, and column `4h + t` of `B`; with `Float32` accumulators
  bit 1 of the row and of the column of an element of `C` are exchanged. In the glue this
  is one more row of the table, a second formula in the position function and that
  exchange (10 lines of code). Per thread: 8 `ld.global`, 8 `st.global` and 1 `mma.sync`;
  no call, no local memory. `mxu_shapes` reports it from compute capability 7.0 on, as the
  only shape for 7.0 ≤ c < 7.5 and as the last, non-default one on later devices, so that
  the test suite runs it on sm_89 like every other shape: exact products, edges, sizes
  that aren't multiples, shared memory, and blocks of 2×2×3 of it. **Tested on sm_89
  only**: that a Volta computes the same, and its speed there, are unverified. (A side
  effect on later devices: a `shape` that only 32×8×4 divides, such as `(32, 8, 12)`, is
  now multiplied with this instruction rather than with zero-padded 16×8×16 ones.)
- **Compute capability 7.5 without tensor cores.** The GTX 16xx cards, and by the same
  chips (TU116, TU117) the T400 to T2000 and MX450 / MX550, report 7.5 like an RTX 20xx.
  NVIDIA's documentation only says that `mma.sync` m16n8k8 and m8n8k16 require sm_75; a
  community answer reports that these cards execute the instruction at low throughput
  (unverified, like the absence of tensor cores itself, for which only secondary sources
  were found: NVIDIA's own pages were not found to state it). The CUDA API has nothing to
  tell them apart, and NVML (a package of its own, not a dependency of CUDACore) only
  reports the architecture, Turing for both. **The rule, which rests on device names:** a
  device of compute capability 7.5 has tensor cores if its name contains `RTX` or the
  word `T4` (RTX 20xx, TITAN RTX, Quadro RTX, T4: the products with tensor cores in
  NVIDIA's list of compute capability 7.5), and none otherwise: `mxu_shapes` then reports
  nothing, and the MXU functions compute in software. An unknown name gives software: if
  that is wrong it costs speed, while a wrongly chosen instruction would rest on the
  unverified report that it executes at all. The list of 7.5 products is closed, so the
  allow-list is too. The name is read on the host, only for 7.5. The rule is a pure
  function (`tensor_cores(capability, name)`), tested with sample names; no such device
  was run.
- **AMD Instinct (CDNA): MFMA.** LLVM's AMDGPU back-end has the `llvm.amdgcn.mfma.*`
  intrinsics for gfx908 (MI100), more for gfx90a (MI200, among them `BFloat16` with `K`
  of the size of the `Float16` ones, and `Float64`), and gfx942 (MI300); the LLVM of
  Julia 1.12 compiles them. Wired for gfx90a and gfx94x with wavefronts of 64, from one
  table: the 16×16×K instruction of each pair of element types above. `Float32` is a
  native instruction there, without the loss of TF32. An MXU is a wavefront of 64 lanes:
  lane `l` holds `K ÷ 4` consecutive elements of row `l % 16` of `A` (from column
  `K ÷ 4 * (l ÷ 16)`), the same of column `l % 16` of `B`, and 4 elements of column
  `l % 16` of `C` (from row `4 * (l ÷ 16)`), as AMD's matrix instruction calculator
  computes them. **Compiled only**, for gfx90a and gfx942 (one MFMA instruction per
  kernel in the assembly, no call), with AMDGPU.jl 2.13.1 on Julia 1.12.7; never run: the
  layout, and that `activelane()` is the lane, are unverified on hardware. Not wired:
  `Int8` (the MI200 has `v_mfma_i32_16x16x16i8`, which LLVM can't select for gfx942, where
  it is a 16×16×32 instruction: seen when compiling), `Float64` (`v_mfma_f64_16x16x4f64`,
  whose block of `C` has another layout), the MI100 (its `BFloat16` instruction has
  another `K`), the 32×32 and 4×4 variants, FP8 and the sparse `smfmac` of the MI300.
- **RDNA 4** has WMMA too (LLVM: `wmma-128b-insts`; AMDGPU.jl: `WMMA_RDNA4`), with 8
  instead of 16 elements of `A` and `B` per lane and other rows of `C`. It is not wired:
  for this PR an RDNA 3 and an RDNA 4 instruction have the same configuration type
  (`MXUConfig{16, 16, 16, TA, Float32, 32, ROCBackend}`), and methods are selected by that
  type, so it would take a parameter that tells them apart.
- **Apple GPUs** are not wired. Since the M1 they have SIMD-group matrices, which Metal.jl's
  main branch provides (`MtlSimdgroupMatrix`, the intrinsics `air.simdgroup_matrix_8x8_*`),
  and it also has a kernel that uses `matmul2d` of Metal Performance Primitives, the way
  to the Neural Accelerators of the M5 and A19 (as reported by the session that read
  Metal.jl; `metal_integration.md` has a proposal for the adapter). Both load whole blocks
  from memory, so edge blocks would have to be staged, as for `wgmma`. It needs someone
  with a Mac, who should first measure whether it is faster than a plain kernel.
- **`wgmma` (sm_90a) and `tcgen05` (sm_100a)** are not wired, and cannot be tested here.
  `wgmma` multiplies 64×N×16 blocks on a warp group of 4 warps, reads `A` from registers or
  shared memory and `B` only from shared memory through a descriptor (base address, strides,
  swizzle mode), and is asynchronous (`wgmma.fence`, `commit_group`, `wait_group`).
  `tcgen05` also keeps the accumulator in tensor memory that the kernel allocates. Both
  would need: MXUs of 128 work-items; `mxu_load_b` as a staging step into shared memory in
  the layout of the descriptor, with the barrier that `mxu_copyto!` leaves to the kernel
  (the per-MXU matrices of `mxu_localmem` give several warp groups of a workgroup their own
  staging area, which that needs; they don't give the layout, the descriptor or the width);
  the fences inside `mxu_muladd` / `mxu_store!`; the instructions themselves, for which LLVM 20
  has no intrinsics (only for the `wgmma` fences), so inline PTX; and a B200 or H100 to run on.

### One kernel for the NVIDIA generations before the B200, and for the B200

- **The mechanism.** A kernel never names an instruction. `mxu_config(backend, TA, TC)` asks
  `mxu_shapes` for the instruction shapes of the active device, which the NVIDIA glue
  answers from its table by compute capability (for `Float16`: 7.5 gives 16×8×8, 8.0 and
  later 16×8×16 first; 7.0 gives 32×8×4; below 7.0 none). The shape and the backend are
  type parameters of the `MXUConfig`, on which the five functions dispatch, so the same kernel compiles to the
  instruction of each generation, and to software where there is none. A launch with a
  configuration that the active device lacks is an `ArgumentError`.
- **Before the B200** (sm_70 to sm_90): the `mma.sync` of a warp. Run on sm_89 only; the
  other capabilities follow the table and were not run.
- **On a B200** (sm_100): the table selects the same `mma.sync` instructions (capability
  8.0 or later). That is expected to work and was never run. Blackwell's own `tcgen05`,
  like Hopper's `wgmma`, is not wired (see above for what they take).
- **For those, the abstraction has:** the choice per device through `mxu_shapes`; the
  `Instruction` parameter, on which a new family of methods would dispatch; `Width` as a
  parameter of the configuration; and a matrix per MXU in shared memory (`mxu_localmem`,
  `mxu_copyto!`) for operands that have to be staged. **It doesn't have yet:** MXUs of 128
  work-items or of one issuing thread, the staging inside the load functions, and
  asynchronous completion. The intent is that such a method set is added as glue, without
  a change to kernels of users. That is unverified until it is run on a B200, which
  `brief_hardware_agents.md` asks for.

## Related PRs, and what this PR would change if they merge

Read on 2026-12-07: the descriptions, and the diffs of the files named.

- **#864 "Add tiles"** (open, conflicts with `main`). A kernel constructed with `tile = N`
  has its workgroups divided into tiles of `N` consecutive work-items, is launched on a 1-D
  grid, and a launch whose geometry doesn't fit throws (`src/backend_launch.jl`,
  `src/launch.jl`). That is the grouping of an MXU ("tile" there means a group of
  work-items, not a block of a matrix). If it merges, an MXU would be a tile of
  `mxu_width(cfg)` work-items: the 1-D launch of `mxu_launch`, and `mxu_index` /
  `mxu_count`, would be built on it. What stays: the padding with a warning where #864
  throws, and with it `hardware_items` and the rule that padding work-items are invalid but
  run `@uniform` statements (in #864 every tile is entirely inside or outside the
  `ndrange`); the width in the `MXUConfig` argument instead of at the construction of the
  kernel; and the software path on PoCL, where #864 has no tiles. Tiles need a power of two
  `N ≤ W`, which the widths of this PR are.
- **#990 "KernelInterface 0.5: only guarantee a sub-group width to kernels that request
  one"** (open, conflicts with `main`). It removes `KI.sub_group_size(backend)`, which
  `mxu_config` reads for `Width` (and the docstring of `mxu_shapes` names), in favour of
  `KI.sub_group_sizes(backend)` and a request `sub_group_size = W` at the construction of a
  kernel, kept in a fifth type parameter of `Kernel`. `mxu_config` would choose `Width`
  from `sub_group_sizes`, and the launch of a kernel with an `MXUConfig` would have to make
  that request, which today is only possible at construction: to be designed. The glues
  don't read the width: they are written for 32 lanes. Its `with_kernel_options` replaces
  the three `compiler_options(obj)...` that this PR turns into
  `compiler_options(obj, launch)...`: a conflict in the same lines.
- **#994 "KernelInterface: dynamic local memory"** (draft, PoCL only, no change to
  `@kernel`). With local memory sized at the launch, the matrices of `mxu_localmem` would no
  longer need the number of MXUs per workgroup at compile time, so the static workgroup
  size could go, once `@localmem` or a counterpart of it offers this.
- **Same lines, care on a rebase:** #862 (unmasked full workgroups: `split` / `emit` in
  `src/macros.jl`, and a `full_group(ctx, ::Launch)` that would have to be false for the
  padded workgroups of an `MXULaunch`), #963 (a check next to `split` in `src/macros.jl`),
  #884 (grid-stride launches: `launch_tuple`, the `Launch` union and `index_type` in the
  lines this PR changes; a grid-stride launch of an `MXULaunch` isn't handled by either).

## Integration with the current PoCL CPU backend

`CPU()` is the PoCL backend: kernels are compiled to SPIR-V and run by the bundled PoCL.
It implements no `mxu_shapes`, so `mxu_config` gives the software configuration, blocks of
32×32×16 on MXUs of `KI.sub_group_size(backend)` work-items (32 on the machine used here).
The launch, the padding to whole MXUs, the edges and the `@uniform` rule are the same code
as on CUDA. The software path uses no sub-group operation, which according to #864 is a
workgroup barrier on PoCL. The test suite runs every MXU kernel there (1937 of the
9717 tests), the configurations in parts included, through an instruction defined by the
tests. PoCL reports the exceptions of kernels, such as the `BoundsError` of an MXU without
a matrix in `mxu_localmem`. Speed: see "Benchmark across devices".

**Possible future integration** (nothing of it is built; [opencl_issue.md](opencl.md#opencl-issue) has the detail):

- Today PoCL exposes no matrix instruction, so the software path is also what a CPU with a
  matrix unit runs (Intel AMX; Arm SME, which the Apple M4 has). MMX, SSE and AVX are
  vector extensions, not matrix units.
- What would change that is `cl_khr_cooperative_matrix` (merged into the OpenCL
  documentation on 2026-12-01, not final): matrices whose scope is the sub-group, and the
  device query `clGetDeviceCooperativeMatrixInfoKHR` for the supported variants. PoCL
  would have to accept the extension (advertise it, answer the query, read the new type
  and instructions from SPIR-V, which it does through the `llvm-spirv` translator) and
  lower the instructions: to plain loops first, which is correct on every CPU, then to
  AMX or SME. No public work on it in PoCL was found (search of the issues and pull
  requests of pocl/pocl on 2026-12-07).
- It would fit without a design of its own for CPUs: on PoCL the work-items of a sub-group
  are loop iterations on one thread, so the runtime can execute a cooperative-matrix
  instruction once per sub-group on that thread. An MXU stays a sub-group, and the glue
  of KernelAbstractions would be the one of an Intel GPU (next section), with the same
  Julia wrappers for the opaque matrix value.
- A design note for that work, from the code as it is: PoCL executes sub-group operations
  as barriers of the whole workgroup (`src/pocl/backend.jl`:
  `KI.supports_independent_subgroups(::POCLBackend) = false`, and the warning in the
  docstring of `POCLBackend`), so all sub-groups of a workgroup have to execute the same
  ones in the same order. An instruction that loads whole blocks needs its edge blocks
  staged through shared memory, with a barrier. If that barrier is `KI.sub_group_barrier()`,
  the staging has to be done by all MXUs of a workgroup alike on such a backend (for
  example unconditionally), not only by those at an edge.

## Intel GPUs and CPU matrix units: the OpenCL / SPIR-V route

Among GPUs this concerns Intel's (XMX), which KernelAbstractions reaches through oneAPI.jl
or OpenCL.jl. NVIDIA and AMD GPUs are reached natively, through CUDA.jl and AMDGPU.jl, and
are not part of it. Among CPUs it concerns those with AMX or SME, through PoCL. On these
devices the same abstraction (the kernel of the user, `MXUConfig`, the launch in whole
MXUs, the backend hook of `mxu_shapes` and the five functions) could provide hardware
MXUs, where the driver provides a matrix instruction; without one, the kernel runs the
software path, as today. Nothing of this was built or run. [opencl_issue.md](opencl.md#opencl-issue) has the
detail; in short:

What exists (primary sources read on 2026-12-07):

- `SPV_KHR_cooperative_matrix` (SPIR-V registry): a matrix type whose storage is spread
  over the invocations of a scope; a load and a store through a pointer with a layout and a
  stride; a multiply-add. Which invocation holds which element is implementation-dependent,
  all operands must be uniform within the scope, and the supported sizes are left to the
  client API.
- `cl_khr_cooperative_matrix` (Khronos OpenCL-Docs, merged into `main` with PR #1533 on
  2026-12-01, and still being finalised; revision 1.0.0 of 2026-01-23; contributors from
  Arm, Intel and Qualcomm): OpenCL accepts such modules with the sub-group as scope, and
  `clGetDeviceCooperativeMatrixInfoKHR` lists the supported variants (`M`, `N`, `K`, the
  element types, saturating or not) for a sub-group size. Behaviour is undefined in a
  kernel "that does not use full subgroups". No driver that implements it is known to us:
  a search of the issues and pull requests of pocl/pocl for "cooperative matrix",
  "joint_matrix", "AMX" and "SME" on 2026-12-07 found nothing.
- `SPV_INTEL_joint_matrix`: additions to the former (packed layout, BFloat16 and TF32
  interpretations). LLVM's SPIR-V backend, which KernelAbstractions uses, has both since
  llvm-project#118578 (merged 2024-12-04), with the matrix as a target extension type;
  that the build in SPIRV_LLVM_Backend_jll emits them is to verify. The
  revision of the specification that it implements (intel/llvm#12497) has a checked load,
  of a block at an offset in a matrix of a given height and width, which sets the elements
  out of bounds to 0. The current text of the specification in intel/llvm no longer has
  it: its status is to verify.
- To verify: which Intel runtimes accept the extensions through OpenCL or Level Zero.
  Reported, not checked by us: Intel's SYCL `joint_matrix` targets Intel AMX and Intel XMX.

**Kept as is:** the kernel of the user; `MXUConfig`, `mxu_config`, `factor`; the launch in
whole MXUs, an MXU being a sub-group (which also gives the full sub-groups that the OpenCL
extension asks for); the `@uniform` rule; the software path as the fallback; the backend
hook, with `mxu_shapes` answered from the device query where a driver has it.

**Needs to change:**

- The edges. The load reads a whole block from memory and the driver owns the layout, so a
  work-item can't put a zero in place of an element beyond the matrix, as the NVIDIA and AMD
  glues do, and `mxu_get` / `mxu_set!` don't apply. Either the checked load does it (see
  above), or edge blocks are staged through a zero-filled buffer in local memory, as
  `wgmma` and `tcgen05` would need (see "Hardware support"). Only a kernel body can
  allocate that buffer today.
- The matrices have to be strided memory of the element type of the instruction: no
  conversion at the load, no arbitrary `AbstractMatrix`.
- The sub-group size has to be requested, as the variants are per sub-group size (#990).
- A device may offer integer variants only with a saturating accumulator, which isn't
  Julia's arithmetic: such variants would not be reported by `mxu_shapes`.

**Additions needed, outside this PR:** Julia wrappers for the matrix type and its
operations (most naturally in SPIRVIntrinsics.jl; target extension types need LLVM 16 or
later, which Julia 1.10 doesn't have: to verify); a backend and a driver that accept the
modules (OpenCL.jl or oneAPI.jl on Intel devices would be the first to try); glue of about
the size of the AMD extension, plus the staging. A first step would be one block
multiplied by a hand-written kernel on such a device against a CPU reference.

Staging the edge blocks is the one piece worth doing once for this, `wgmma`, `tcgen05` and
Apple's `matmul2d`.

## Changes by file

- `src/mxu.jl` (new): what all kinds of matrix units share: the configuration, the five
  functions with docstrings, the checks, and `mxu_index` / `mxu_count` for a kernel that
  handles itself that a workgroup isn't an MXU.
- `src/mxu_thread.jl` (new): the units in which every work-item holds its elements of a
  block in its own registers, which are all of today: `mxu_get` / `mxu_set!`, and the
  software implementation.
- `src/mxu_blocks.jl` (new): the layer on top that handles this for the kernel: `mxu_blocks`,
  `mxu_muladd!`, `mxu_localmem`, `mxu_copyto!`; and blocks that aren't one device instruction
  (`factor`, `shape`), multiplied in parts. It uses the two through `mxu_shape`, `mxu_width`, `mxu_index`,
  `mxu_count`, `mxu_get`, `mxu_set!`, the five functions and the internal `mxu_instruction`.
  The other way, `mxu_config` calls its `mxu_block_shape` (the `factor`), makes on a device
  with instructions the configurations that its parts multiply, and `mxu.jl` has the
  `public` list and the names that `@kernel` checks.
- `src/launch.jl`, `src/backend_launch.jl`: `MXULaunch`, padding (`hardware_items`), the
  error for collectives with workgroups that aren't whole MXUs, `compiler_options(obj, launch)`.
- `src/macros.jl`: `callee_name` factored out of `is_macrocall`; the two `check_mxu` calls;
  the method that marks a kernel with `unsafe_indices = true`.
- `ext/CUDACoreExt.jl` (new), `ext/AMDGPUExt.jl`, `Project.toml` (CUDACore as
  a weak dependency).
- `test/mxu.jl` (new, in the test suite of every backend), `test/runtests.jl` (`mxu_config`
  with a stub backend), `test/testsuite.jl`.
- `examples/tensor_matmul.jl`, `examples/tensor_matmul_shared.jl` (new, run by the tests),
  `examples/tensor_matmul_benchmark.jl` (new, not run by the tests: see "Performance").
- `docs/src/kernels.md` (section "Tensor cores (MXUs)"), `api.md`, `implementations.md`, `index.md`.

## Cost of the change

**Code size**, in lines against `main` (5f610a0):

| | added | removed |
| --- | --- | --- |
| `src/mxu.jl` (new) | 210: 61 code, 110 docstrings, 21 comments | |
| `src/mxu_thread.jl` (new) | 105: 59 code, 12 docstrings, 23 comments | |
| `src/mxu_blocks.jl` (new) | 177: 96 code, 40 docstrings, 26 comments | |
| `src/backend_launch.jl`, `launch.jl`, `macros.jl`, `KernelAbstractions.jl` | 64 + 27 + 19 + 3 | 3 + 2 + 3 |
| `ext/CUDACoreExt.jl` (new) | 104: 73 code | |
| `ext/AMDGPUExt.jl`, `Project.toml` | 91 (WMMA 40, MFMA and the choice between them 51) + 3 | |
| `test/mxu.jl` (new), `test/runtests.jl`, `test/testsuite.jl` | 660 + 68 + 5 | |
| the three examples (new) | 62 + 60 + 93 | |
| `docs/src` | 259 | |

`src` gains 605 lines, 216 of them code in the three new files: 18.7 % of the 3 230 lines of
`src/*.jl` on `main` (7.5 % of the 8 062 lines of all of `src/`, which includes the PoCL
backend).

**Precompilation and loading of KernelAbstractions**, `main` against this tree, Julia
1.12.7, in an environment with only KernelAbstractions and KernelInterface, 2026-12-07,
a fresh process each, alternating:

| | `main` | this tree |
| --- | --- | --- |
| `Base.compilecache`, 3 runs each: range (median) | 93.9–95.6 s (94.3 s) | 94.2–95.0 s (94.4 s) |
| `using KernelAbstractions`, 3 runs each: range (median) | 1.01–1.09 s (1.03 s) | 1.01–1.28 s (1.05 s) |
| cache files | 323 kB + 29.07–29.09 MB | 351 kB + 29.43–29.45 MB (+1.2 %) |
| functions / methods defined in the module | 197 / 276 | 237 / 334 |

No difference in time beyond the noise, on the final tree. (The machine was slow that day,
see "Performance": the same precompilation took 27 s on 2026-12-04. The comparison is
within the day.)

**Existing functions that gain methods or are widened:** one method each of `index_type`,
`group_position`, `local_linear`, `group_linear`, `local_position` and `validindex` for
`MXULaunch`; `compiler_options` from 1 to 3 methods (it now also takes the launch); the
`Launch` union and `launch_workgroupsize` are widened. Whether this invalidates compiled
code of packages that depend on KernelAbstractions was not measured.

**Existing kernels**, without a configuration, against the base commit (Julia 1.12.7, CPU):
inference of the launch 14.9 ms vs 16.1 ms and first launch 58.8 ms vs 68.8 ms (minima; no
difference beyond noise); expansion of `@kernel` 288 µs vs 286 µs for a two-statement
kernel and 852–860 µs vs 844–849 µs for a 20-line one (the scan for MXU calls), all of
2026-12-04. The method that `@kernel` adds since for `unsafe_indices` kernels: on
2026-12-08, Julia 1.13.3, minima of 3 alternating processes with 3 rounds each, the tree
before it vs the final tree: 366 vs 366 µs and 2 198 vs 2 267 µs for these two kernels,
547 vs 579 µs and 1 801 vs 1 830 µs for the same with `unsafe_indices = true`, with rounds
that differ by a factor of two on that machine: no difference shown. Run time: the kernel of `examples/performant_matmul.jl` took 669 ms on `main`
and 662 ms on this tree (2026-12-07, one thread). Host cost of the launch check: 0.9 µs per
launch of a kernel on the instructions (a launch: 4.0 µs; without MXUs: 2.5 µs), none in
software.

**The new CUDA extension** (`ext/CUDACoreExt.jl`, loaded with CUDA.jl) adds a
precompilation of its own, once per version of the packages: 3.0–3.3 s on 2026-12-04; on
2026-12-07, as `Pkg.precompile` reports it while other packages precompile, 4.3 s on Julia
1.12.7, 2.3 s on 1.10.13 and 5.2 s on 1.13.3. Loading it takes 1.1–1.5 ms per session
(`@time_imports`; 3.9–5.8 ms on 2026-12-07). The alternative is to put this glue into
CUDA.jl, as the AMD glue is in an extension that already existed: a decision for the
maintainers of both packages.

**Not measured:** invalidations in dependent packages; the precompilation time of
KernelAbstractions on Julia 1.10 and 1.13; the cost of the addition to the AMDGPU
extension (no AMD GPU; AMDGPU.jl was not loaded on 2026-12-07).

## Testing

`test/mxu.jl` checks exact products (values chosen so that any order of additions is exact,
also in a `Float16` accumulator): software, parts with a test instruction that every device
has, and on CUDA every instruction of every pair of element types, `factor = (2, 4)` and
shapes that aren't whole parts; `BFloat16` in software and on the instructions when
BFloat16s.jl is loaded (it is with CUDA.jl); matrices of one element, whole and partial
blocks, no columns; workgroups of any size and shape, dynamic for every configuration and
static for one in software and one on the instructions (the padding of a launch doesn't
depend on the configuration); poisoned margins
around views (nothing outside a matrix is read or written); blocks in shared memory through
`mxu_copyto!`, with workgroups of one and several MXUs, which share a block or have a
matrix each (`mxu_localmem`, with 1, 2 and 3 MXUs per workgroup that aren't whole, an MXU per
block and fewer); the warning for padded workgroups (`@test_logs`: static and dynamic
sizes, none for whole MXUs of any shape, without a requested size, or without a
configuration); `mxu_blocks` with fewer, as many and
more MXUs than blocks; a randomized sweep of arbitrary shapes and types; zeros beyond a
matrix (`Inf * 0 = NaN` on every path); `mxu_fill` with a value and a store by a launch of
one work-item; the launch geometry; the launch errors (another backend, an instruction the
device doesn't have); `unsafe_indices`, at the macro and at the launch of a kernel whose
MXU calls are in a function it calls; collectives; the errors of `@kernel`; the message
for a software configuration (once, and none with instructions); software blocks with
elements of the matrices beside them that the accumulator type can't hold; that the
padding warning is given per kernel; `mxu_muladd!` for every configuration, on sizes that
aren't whole blocks, added to what `C` has; that every function for kernels throws when called
outside of one; and the rule for the tensor cores of compute
capability 7.5, with sample device names.

| check | Julia | backend | result |
| --- | --- | --- | --- |
| MXU test suite | 1.12.7, 1.10.13, 1.13.3 | CPU (PoCL) + CUDA (RTX 4060 Laptop, CUDA.jl 6.6.0) | 9717 / 9717 each (CPU 1937, CUDA 7780), on the final tree (2026-12-07; 1.13.3 on 2026-12-08). 8214 before the additions of 2026-12-07: the instruction of Volta as one more shape, with blocks of 2×2×3 of every instruction, and the tests of the list above from `unsafe_indices` at the launch on |
| both examples | 1.12.7, 1.10.13, 1.13.3 | CPU, CUDA | 8 / 8 each, on the final tree |
| docs build with doctests | 1.12.7 | | passes, 2026-12-08 on the final tree (the doctest of the manual prints the software message) |
| mutation checks (ways of breaking the implementation, one process each) | 1.12.7 | CPU, CUDA | run on 2026-12-04, before the split into two files and the renaming of `mxu_tile`, and not rerun since: all 35, 34 detected (software path 9, bounds and padding 4, `mxu_config` 2, parts 2, `@kernel` 4, `mxu_copyto!` 2, `mxu_localmem` (then named `mxu_tile`), `mxu_blocks`, the launch check, the padding warning 3, NVIDIA glue 5 of 6). Reversing the elements within the integer registers of both operands is not detected, because it computes the same product (the terms of a dot product in another order). The runs caught two gaps in the tests, both closed: a dropped assertion on `factor`, and a launch without a requested workgroup size that happened to be whole MXUs |
| PTX per thread (`ld.global` / `st.global` / `mma.sync`) | 1.12.7 | CUDA | with CUDA.jl 6.5.1 (2026-12-04): 16×8×16: 12/4/1, 16×8×8: 6/4/1, 32×32×16: 32/32/8, 64×64×16: 64/128/32, 20×12×24: 30/12/8; software 32×32×16: 12 loads per term; no local memory, only the 4 exception calls. With CUDA.jl 6.6.0, which reports exceptions inline instead of calling (8 more `st.global`, no call), on the final tree: 16×8×16: 12/12/1 (490 lines), `factor = (2, 4)`: 32/40/8, 16×8×8: 6/12/1, 32×8×4 (m8n8k4): 8/16/1 for both accumulator types, 2×2×3 of it: 48/40/12, software: 12/40/0; no local memory, no call. For the five kernels that existed (default, `factor = (2, 4)`, software, the staged kernel with 1 and 4 MXUs) the PTX is the one of the tree before 2026-12-07, line by line up to label numbers |
| PTX of the two files against one file with both | 1.12.7 | CUDA | identical for default blocks, `factor = (2, 4)` and software; the staged kernel differs only in the number in the name of `julia_throw_boundserror_…` (2026-12-07, before `mxu_thread.jl` was split off `mxu.jl`: that is a move of 252 lines, compared as text, and the PTX of the row above is from after it) |
| AMD glue compiled offline (AMDGPU.jl 2.13.1), nothing run | 1.12.7 | | on the final tree: gfx1100: 1 `v_wmma_f32_16x16x16_f16`, 1 `v_wmma_f32_16x16x16_bf16`; gfx90a and gfx942: 1 `v_mfma_f32_16x16x16f16`, 1 `v_mfma_f32_16x16x16bf16_1k`, 1 `v_mfma_f32_16x16x4f32` each (gfx942 prints them as `…16_f16`, `…16_bf16`, `…4_f32`); 0 in software; no call. The choice of the instructions by the architecture of the device was not executed |
| whole `Pkg.test` | 1.13.3, 1.10.13 | CPU (PoCL) | passes on both, on a copy of the final tree (CPU back-end 4771 and 4768 tests; `mxu_config` 36; Enzyme 10) |
| randomized sweeps of shapes, types and launches, 40 trials per mode and seed | 1.12.7 (2 seeds), 1.10.13, 1.13.3 | CPU, CUDA | 480 + 720, 240 + 360, 240 + 360: all pass (2026-12-04, not rerun since; the test suite has a sweep of its own); the hardware mode draws all pairs of element types |
| Runic | 1.12.7 | | clean (the 15 changed or new `.jl` files) |


## Performance

### Benchmark across devices

`examples/tensor_matmul_benchmark.jl` is one script to run unchanged on every device:

```
julia examples/tensor_matmul_benchmark.jl "using CUDA; CUDABackend()" [n]
```

The first argument is an expression that gives the backend (`CPU()` without it), `n` the
size of the matrices (4096, or 1024 on the CPU). For `Float32`, and for every pair of
element types that the device has instructions for, it multiplies `n×n` matrices with:

- the kernels that the repository already had: `examples/matmul.jl` (one work-item per
  element) and `examples/performant_matmul.jl` (16×16 workgroups through shared memory);
  their definitions are evaluated from the files, which are unchanged;
- `LinearAlgebra.mul!` on the arrays of the backend, which is the library of the vendor
  where the package of the backend has a routine for the element types, and a generic
  kernel otherwise. With CUDA.jl 6.6.0 (read in its source): CUBLAS `gemm` for `Float32`
  and `Float64`, CUBLAS `gemmEx` for `Float16` → `Float32`, `Float16` → `Float16`,
  `BFloat16` → `Float32` and `Int8` → `Int32` (the latter only for sizes that are multiples
  of 4), and the generic kernel of GPUArrays.jl for `UInt8` → `Int32`. On `CPU()` the
  arrays are `Array`s, and it is the BLAS of Julia (OpenBLAS), not a library of the vendor
  of the CPU;
- the kernel of `examples/tensor_matmul.jl`: with default blocks, with the best of the
  factors (2, 4), (4, 4), (4, 8) and (8, 8), and with blocks of 32×32×16 in software.

All of them are measured the same way. Each first has to compute a 70×70 product exactly
(the operands are -1, 0 and 1, or 0 and 1, so every element type and order of additions is
exact), else it is reported as 0. The rate is 2n³ / time of the best launch, of at least 5
launches and 2 seconds after a first one, with `synchronize`. The script prints the
description of the device, whether MXU instructions of the device are used, and the rows
of these tables, in GFLOP/s. The tables are split by the hardware, not by what this PR
supports ("Which devices have a hardware MXU"): a device of the first group whose
instructions aren't wired prints the `Float32` rows only, in software.

Devices with a hardware MXU:

| `A`, `B` → `C` | kernel | RTX 4060 Laptop GPU (sm_89), CUDA.jl 6.6.0, 4096×4096 | NVIDIA B200 | AMD RDNA 3 |
| --- | --- | --- | --- | --- |
| `Float32` → `Float32` | matmul.jl | 227 | | |
| `Float32` → `Float32` | performant_matmul.jl | 726 | | |
| `Float32` → `Float32` | `LinearAlgebra.mul!`: CUBLAS | 6 760 | | |
| `Float32` → `Float32` | MXU, default blocks 32×32×16, in software | 1 980 | | |
| `Float16` → `Float32` | matmul.jl | 405 | | |
| `Float16` → `Float32` | performant_matmul.jl | 734 | | |
| `Float16` → `Float32` | `LinearAlgebra.mul!`: CUBLAS | 26 700 | | |
| `Float16` → `Float32` | MXU, default blocks 16×8×16 | 3 250 | | |
| `Float16` → `Float32` | MXU, best `factor` | 13 500 with (4, 8) | | |
| `Float16` → `Float32` | MXU, blocks 32×32×16 in software | 2 020 | | |
| `Float16` → `Float16` | matmul.jl | 445 | | |
| `Float16` → `Float16` | performant_matmul.jl | 766 | | |
| `Float16` → `Float16` | `LinearAlgebra.mul!`: CUBLAS | 44 700 | | |
| `Float16` → `Float16` | MXU, default blocks 16×8×16 | 3 110 | | |
| `Float16` → `Float16` | MXU, best `factor` | 15 200 with (4, 8) | | |
| `Float16` → `Float16` | MXU, blocks 32×32×16 in software | 2 290 | | |
| `BFloat16` → `Float32` | matmul.jl | 390 | | |
| `BFloat16` → `Float32` | performant_matmul.jl | 734 | | |
| `BFloat16` → `Float32` | `LinearAlgebra.mul!`: CUBLAS | 26 900 | | |
| `BFloat16` → `Float32` | MXU, default blocks 16×8×16 | 3 170 | | |
| `BFloat16` → `Float32` | MXU, best `factor` | 12 600 with (4, 8) | | |
| `BFloat16` → `Float32` | MXU, blocks 32×32×16 in software | 2 010 | | |
| `Int8` → `Int32` | matmul.jl | 417 | | |
| `Int8` → `Int32` | performant_matmul.jl | 842 | | |
| `Int8` → `Int32` | `LinearAlgebra.mul!`: CUBLAS | 21 400 | | |
| `Int8` → `Int32` | MXU, default blocks 16×8×32 | 3 430 | | |
| `Int8` → `Int32` | MXU, best `factor` | 13 800 with (4, 8) | | |
| `Int8` → `Int32` | MXU, blocks 32×32×16 in software | 2 170 | | |
| `UInt8` → `Int32` | matmul.jl | 430 | | |
| `UInt8` → `Int32` | performant_matmul.jl | 878 | | |
| `UInt8` → `Int32` | `LinearAlgebra.mul!`: generic kernel of GPUArrays.jl (CUBLAS has no routine) | 3 330 | | |
| `UInt8` → `Int32` | MXU, default blocks 16×8×32 | 3 560 | | |
| `UInt8` → `Int32` | MXU, best `factor` | 14 400 with (4, 8) | | |
| `UInt8` → `Int32` | MXU, blocks 32×32×16 in software | 2 500 | | |
| `Float64` → `Float64` | matmul.jl | 114 | | |
| `Float64` → `Float64` | performant_matmul.jl | 226 | | |
| `Float64` → `Float64` | `LinearAlgebra.mul!`: CUBLAS | 219 | | |
| `Float64` → `Float64` | MXU, default blocks 8×8×4 | 193 | | |
| `Float64` → `Float64` | MXU, best `factor` | 219 with (4, 4) | | |
| `Float64` → `Float64` | MXU, blocks 32×32×16 in software | 248 | | |

(B200 and AMD RDNA 3: to be run. The laptop column: one run of 2026-12-07, Julia 1.12.7,
on the final tree. An earlier run of that day, before the last changes, differed by up to
10 % in either direction in the MXU rows, and by more in some `matmul.jl` rows: the noise
of this machine, not the changes, which leave the PTX of these kernels as it was.)

Devices without one (the MXU functions compute in software):

| `A`, `B` → `C` | kernel | Core i7-14650HX, `CPU()` (PoCL), 24 threads, 1024×1024 |
| --- | --- | --- |
| `Float32` → `Float32` | matmul.jl | 2.58 |
| `Float32` → `Float32` | performant_matmul.jl | 21.4 |
| `Float32` → `Float32` | `LinearAlgebra.mul!`: OpenBLAS, 12 threads | 111 |
| `Float32` → `Float32` | MXU, default blocks 32×32×16, in software | 22.8 |

(One run of 2026-12-08, Julia 1.12.7, on the final tree. No other device was run.)

What the comparison with `mul!` shows: the distance between a short portable kernel and
the tuned library of the vendor, for the cases the library has. On this GPU the library is
2.0 to 2.9 times faster than the MXU kernel with its best factor for the half-precision
types, 1.6 times for `Int8`, and equal for `Float64`. It has no routine for `UInt8`, and
is a call for whole matrices of these element types, not something to compose in a kernel.
For `Float32` it is 3.4 times faster than the software path, which uses no tensor cores
(TF32 is deliberately not wired, see "Hardware support"). Which instructions CUBLAS uses
was not examined. On the CPU, OpenBLAS is 5 times faster than the kernels through PoCL.

Is the example the fastest short kernel? The kernel of `examples/tensor_matmul.jl` is, of
what was tried; its fastest launch is not the one the example shows, but a larger `factor`,
which stays the argument of the user as the best one depends on the device. On this GPU,
`Float16` → `Float32`, 2026-12-07, best of 6 interleaved rounds: (1, 1) 3 032, (2, 4)
7 590, (4, 4) 11 309, (8, 4) 11 356, (4, 8) 12 738, and much slower beyond: (8, 8) 4 877,
(4, 16) 4 410, (8, 16) 4 099, (16, 8) 3 759. Not faster than the dynamic launch with
(4, 8): static workgroups of 1, 2, 4 or 8 MXUs (14 017, 13 781, 13 945, 12 631 in that
order, within the noise of the session), `inbounds = true` on the kernel (12 853; it
changes no result on sizes that aren't whole blocks, as the MXU functions check the edges
themselves), a factor along `K` and staging through shared memory (both slower, see
below).

`Float64` is multiplied with the instruction (m8n8k4) where the device has it. That is a
decision: a user who asks for an MXU configuration gets the instruction of the device, for
every pair of element types that has one, and `mxu_config` does not measure. On this
consumer GPU the software path measured faster for `Float64` (242–248 vs 193–220 GFLOP/s);
no other GPU was measured.

### Earlier measurements on the RTX 4060 Laptop

Of 2026-12-03 and 2026-12-04, with CUDA.jl 6.5.1; compare within a table, not across
sessions (see the end of this section).

- The table of factors and controls under "The shape of the blocks". `mxu_config` with
  `factor = (2, 4)` equals the composition by hand (10 431 vs 10 378).
- The other instructions of a pair of element types, with blocks of their own shape:
  16×8×8 is as fast as 16×8×16 (3 963 vs 3 935 for `Float16` → `Float32`, alike for
  `Float16` → `Float16` and `BFloat16`), and 8×8×16 slower than 16×8×32 for the integers
  (2 646 vs 3 924 for `Int8`, 2 650 vs 3 941 for `UInt8`).
- `mxu_blocks` giving the MXUs of a workgroup equally many blocks costs nothing measurable:
  the example kernel with the earlier and the new iterator, interleaved in one process,
  best of 4 rounds: 3 761 vs 3 923 by default, 9 962 vs 10 159 with `factor = (2, 4)`,
  2 452 vs 2 467 in software. Nor does the launch warning: 9.8 µs vs 9.9 µs for a padded
  launch after the first, 10.0 µs vs 9.8 µs for a whole one.
- Software implementations, `Float32` into `Float32`:

| | GPU, GFLOP/s | CPU, 24 threads (1008×512 * 512×2000) | CPU, 1 thread |
| --- | --- | --- | --- |
| first software implementation (a `K`-term dot product per element) | 287 (497 with 16×16×16) | 34.6 ms | 361 ms |
| software implementation of this PR (rectangles), blocks of 32×32×16 | 2 666 | 12.2 ms | 135 ms |
| the same with blocks of 16×16×16 | 1 384 | 13.4 ms | 192 ms |
| a kernel with shared memory as in `examples/performant_matmul.jl`, 16×16 | 872 | 14.2 ms | 139 ms |

The sessions differ, more than the rounds of one session. On 2026-12-07 everything was
slower than on 2026-12-04, with the final code and with code that this PR doesn't touch:

- GPU: the example at 3 690–3 720 by default and 9 860–9 880 with `factor = (2, 4)` (best
  of 12 to 15 rounds, the same with CUDA.jl 6.6.0 and 6.5.1), against 3 918–3 998 and
  10 307–10 431. The generated code is the one of then: with CUDA.jl 6.5.1 the PTX of the
  example kernel has the 553 lines and the counts of the "Testing" table.
- CPU: the software row above took 90 ms with 24 threads and 682 ms with one, against
  12.2 ms and 135 ms. The kernel of `examples/performant_matmul.jl`, which this PR doesn't
  touch, took the same on the base commit and on this tree (669 ms and 662 ms, one thread,
  same sizes), and the same with the package versions of 2026-12-02. So this is not the
  change; what made the machine slower was not found.

## Limitations

- **Never run on AMD hardware.** The AMD glue is only compiled offline, for gfx1100 (WMMA)
  and for gfx90a and gfx942 (MFMA): one matrix instruction per pair of element types. The
  examples are not marked `# INCLUDE ROCM`, so AMDGPU.jl's CI doesn't run them.
- Not run on a B200 or any GPU other than an RTX 4060 Laptop; sm_75 not run; the
  instruction of sm_70 was run on sm_89 only.
- Whether a device of compute capability 7.5 has tensor cores is decided by its name.
- What the hardware has and isn't wired is listed under "Hardware support".
- A matrix per MXU in shared memory takes a static workgroup size, and shared memory for
  all MXUs of a workgroup: M×K + M×N elements each in the example.
- The default block is one instruction, which is slow (see the table): pass a `factor`.
- Misuse that stays undetectable, and why:
  - *MXU calls inside functions that a kernel calls from an ordinary statement, under another
    name, passed as values, or produced by a macro.* `@kernel` only sees the names in its
    body. What is caught of this: with `unsafe_indices = true`, the launch with a
    configuration is an error, whatever the kernel calls. What is not: in a kernel with
    the bounds check, such a call outside of a `@uniform` statement runs on incomplete
    MXUs (not on the padding, nor outside of the `ndrange`). A type-based guard was
    considered (give ordinary statements a configuration for which the MXU functions have no methods), but it means rebinding every argument of every
    kernel around every ordinary statement: a reassigned argument that a closure captures is
    boxed, which breaks GPU compilation of existing kernels, and scoping the rebinding with
    `let` would hide variables that a statement defines from the next ones.
  - *Control flow or block positions that differ between the work-items of an MXU.* A
    work-item only knows its own values; comparing them across the MXU takes communication
    between work-items at every call, which is a run-time cost and isn't available on every
    backend.
  - *Writing to a matrix while a software block refers to it.* In software a block is a
    reference, which is what makes it cheap (on hardware it is a copy in registers). Copying
    it eagerly costs the loads the implementation avoids, and detecting the write takes
    tracking every store of the kernel.
  - *Staging in shared memory without `@synchronize`.* That is a data race between
    work-items, which can only be found at run time, or by a data-flow analysis of the kernel
    that the macro doesn't have.
  Conversely, a user's own function named like an MXU function is rejected in an ordinary
  statement.
- `unsafe_indices = true` with an MXU configuration is an error by design, at the macro
  for the calls it sees and at the launch otherwise. Making it work is possible:
  a guard that skips only the padding work-items, about five lines and two methods, without
  run-time cost. It was not done because the macro cannot know whether a configuration will
  be passed, so it would have to restructure every existing `unsafe_indices` kernel
  (hoisting of `@uniform`, `@private` and `@localmem`).
- **Noted shortcoming: collectives and `unsafe_indices` are recorded per kernel name, not
  per method** (by the first method that `@kernel` defines under a name). With several
  methods under one name, the MXU launch can therefore refuse workgroups that aren't whole
  MXUs needlessly, or pad them and let a `@groupreduce` / `@groupscan` run with padding
  work-items, which then writes out of bounds in its shared memory; likewise only the
  `unsafe_indices` of the first method counts. Workaround: different names. A fix needs a
  record per method.
- The functions for kernels throw outside of one, but as the `MethodError` of the
  work-item function that they call (`get_local_id`), not with a message of their own: a
  clearer one would take a method of KernelInterface's functions for the host, or a cost
  in device code.
- An empty `ndrange` launches nothing, so nothing is computed.
- Elements are converted to `TA` as by `convert`: a `Float64` too large for `Float16` becomes
  `Inf`. Hardware and software can round differently.
- A backend that launches kernels itself has to pad the workgroups likewise.
- The software path is simple rather than tuned.
- A miscompilation by NVIDIA's `ptxas` (`-O1` and above) can affect kernels that subtract a
  run-time 64-bit value whose low word is zero from the quotient of a division by a constant
  that isn't a power of two, as the software path computes for some shapes (`lane ÷ P`). The
  tests add offsets instead.

<details>
<summary>Reproducer of the <code>ptxas</code> miscompilation</summary>

```julia
# The 64-bit difference of a zero-extended `mul.hi.u32` and a kernel parameter has a wrong
# high word when the low 32 bits of the parameter are zero, at -O1 and above.
using CUDA

ptx(op) = """
.version 7.0
.target sm_75
.address_size 64

.visible .entry repro(
	.param .u64 out,
	.param .u64 y
)
{
	.reg .b32 	%r<4>;
	.reg .b64 	%rd<8>;

	ld.param.u64 	%rd1, [out];
	ld.param.u64 	%rd2, [y];
	mov.u32 	%r1, %tid.x;
	or.b32 	%r2, %r1, 32;
	mul.hi.u32 	%r3, %r2, 477218589;
	cvt.u64.u32 	%rd3, %r3;
	$op.s64 	%rd4, %rd3, %rd2;
	cvt.u64.u32 	%rd5, %r1;
	shl.b64 	%rd6, %rd5, 3;
	add.s64 	%rd7, %rd1, %rd6;
	st.global.u64 	[%rd7], %rd4;
	ret;
}
"""

# out[t + 1] = (t | 32) ÷ 9 - y (or + y, which is compiled correctly), for the threads t = 0:31
expected(op, y) = [(op == "sub" ? (-) : (+))(Int64(((t | 32) * 477218589) >> 32), y) for t in 0:31]

arch = "sm_$(capability(device()).major)$(capability(device()).minor)"
dir = mktempdir()
ptxas = first(CUDA.CUDACore.CUDA_Compiler.ptxas().exec)
for op in ("sub", "add"), opt in ("-O0", "-O1", "-O3")
    source, cubin = joinpath(dir, "$op.ptx"), joinpath(dir, "$op$opt.cubin")
    write(source, ptx(op))
    run(`$ptxas --gpu-name $arch $opt --output-file $cubin $source`)
    f = CuFunction(CuModule(read(cubin)), "repro")
    for y in (0, 1, 2^32, -2^32, 5 + 2^32)
        out = CUDA.zeros(Int64, 32)
        cudacall(f, Tuple{CuPtr{Int64}, Int64}, out, y; threads = 32)
        Array(out) == expected(op, y) || println(op, " ", opt, ", y = ", y, ": WRONG")
    end
end
```

</details>

## Questions for reviewers

- Is `factor` the right way to offer blocks of several instructions, and should the default
  stay one instruction although it is the slow configuration?
- Is the syntactic check in `@kernel` welcome, in particular the one that the configuration
  is an argument of the kernel, given that it also rejects a user's function of the same name?
- The software layout is computed by a `@generated` function so that the tuple sizes are
  constants. Is that acceptable here?
- Should the examples be marked `# INCLUDE ROCM` once someone has run them on an AMD GPU?
- `mxu_blocks` and `mxu_copyto!` are conveniences over the lower-level functions. Are they
  wanted in the API?
- For OpenCL / SPIR-V devices: a cooperative matrix is an opaque SPIR-V value, for which
  Julia has no type. Which route would the maintainers of GPUCompiler.jl and
  SPIRVIntrinsics.jl accept: a stack slot of the opaque type behind a pointer, a
  placeholder type that a compiler pass rewrites, or general support for opaque types?

🤖 Generated with [Claude Code](https://claude.com/claude-code)
