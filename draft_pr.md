# Workgroup matrix multiply-accumulate

Draft proposal to integrate tensorcores/matrix-multiply-units, so-called MXUs into KA. Summary: abstract the idea that a matmul is happening within a workgroup through a number of warps in sync of a user-selected number of tiles. Padding of tiles and threads is integrated. All matmul-like units, including the CPU AMX and similar, can fit into that structure, provided the hardware-plugins exist (CPU AMX still needs one), demonstrated through integration of several generations of NVIDIA architecture. Library source grows 10.7% by line count. The fastest precompile took 1.28 s longer than `main`. Five existing kernels generated identical optimized device LLVM.

This is a first proposal draft tested on RTX PRO 6000 Blackwell Server Edition and B200 (RTX 4060 testing is pending), but the performance is still underwhelming so work in progress. Also there is probably some more abstractions that can be added at the lowest level in the CUDACoreExt, still reviewing. Discussion, comments, ideas, contributions welcome. A lot of the performance relies on writing the kernel in a parametric way, where parameters (tiles) are then optimized by hardware: users can write generic code, and then without hardware-specific knowledge beyond what a tensorcore is, run a parameter search.


## Proposal

A kernel can compute `C += A * B` in workgroup-local memory and consume C before global store.
Host GEMM cannot access that live tile. For standalone 4096² GEMM, the same portable kernel is
16.7× faster than previous KA on RTX PRO and 33.5× on B200, reaching 31% and 30% of cuBLAS
throughput respectively. [Shared C example](examples/tensor_matmul_shared.jl) · [Measurements](#performance-results)

```julia
using KernelAbstractions
using KernelAbstractions: mxu_load_c, mxu_muladd, mxu_store!

@kernel function accumulate_tile!(C, @Const(A), @Const(B))
    work = @mxumem (Float16, Float32) (64, 64, 64)
    @uniform begin
        acc = mxu_load_c(work, C)
        for k in 1:64:size(A, 2)
            ks = k:min(k + 63, size(A, 2))
            acc = mxu_muladd(work, view(A, :, ks), view(B, ks, :), acc)
        end
        mxu_store!(work, C, acc)
    end
end

backend, group = CPU(), (16, 16)
A, B = ones(Float16, 64, 70), ones(Float16, 70, 64)
C = fill(2.0f0, 64, 64)
accumulate_tile!(backend, group)(C, A, B; ndrange=group)
synchronize(backend)
@assert all(==(72.0f0), C)
```

`@mxumem (TA,TC) (M,N,K)` declares the **maximum product for the whole workgroup**, with inputs
read as `TA` and accumulated in `TC`. Supply the workgroup size at construction or via `workgroupsize=`.
Launch selects the device-specific workspace. The group reserves it at entry and seeds C once.
The caller decides how many input pairs to accumulate before publishing C. For one visible update,
`mxu_muladd!(work, C, A, B)` combines the load, multiply and store.

| Launch size | Workgroup product | One FP16 warp instruction on RTX PRO |
| --- | --- | --- |
| (16,16) = 256 work-items | (64,64,64) = 64 rows × 64 columns × 64 K terms | (16,8,16) = 16 rows × 8 columns × 16 K terms |

### Terminology

`mxu_shape(work)` is the declared tile. Within each workgroup, `mxu_width`, `mxu_index` and
`mxu_count` give threads per unit, 1-based unit index and unit count.

## Technical integration

The caller chooses the output rectangle and each pair of A/B regions. Each can be global or
shared. All work-items participate under `@uniform`. Keep C disjoint from A/B and synchronize
shared producers. [Multi-workgroup example](examples/tensor_matmul_optimized.jl)

For A `(m,k)` and B `(k,n)`, KA checks C is `(m,n)` and `m≤M, n≤N, k≤K` before writing.
Short inputs read as zero and only valid C is stored. Empty K contributes nothing.
The backend chooses the smaller instructions and K steps inside each input pair.
[Contract](docs/src/kernels.md)

The same 64³ FP16→FP32 declaration selects different instructions on two Blackwell GPUs.

- **RTX PRO.** KA assigns output pieces to eight warps. Each traverses K using `mma.sync`.
  `factor=(p,q[,d])` groups instructions within the declared shape. Scalar fallback reuses the
  schedule and warns once per device/type pair. Unsupported pairs error. FP32 retains full precision.
- **B200 SM100a/f.** One workspace reserves shared A/B panels and tensor memory (TMEM) for C.
  Sets of four warps seed and export C. One work-item issues the K16 multiplies for each panel
  and waits before the group reuses it. The 64³ declaration needs at least four warps.
  An 8×8 launch or multiple workspaces select warp MMA.

KA implements the inner K loop and bounds checks. The caller controls when to load and publish C.
A register adapter supplies shapes, lane layouts, register types and a multiply. KA builds
native vector registers directly from those layouts. AMD uses one layout for A rows and B
columns. B200 also supplies shared panels, tensor-memory transfers and
their fences. Both paths use the same coordinates to load and store C.
[CUDA source](ext/CUDACoreExt.jl) · [Backend hooks](docs/src/implementations.md)

FP16 warp instructions cover four 8×8×4 products on Volta, 16×8×8 on Turing, and 16×8×16
on Ampere through Hopper. AMD supports RDNA3 WMMA and MI200/MI300 MFMA.
[AMD handoff](brief_hardware_agents.md) · [Prototype decisions](MXU.md)

### Testing

Julia 1.13.3 passed the package suite (2,956 CPU back-end checks) and docs/doctests.
The resident API passed 124 workgroup checks on PoCL, 196 on RTX PRO and 247 on B200,
covering seeded edges and all eight memory placements. Per-element counters confirmed one
C read and one write across 16 caller-selected B200 panels, and zero accesses for empty K
in the optimized kernel.
PoCL's software selection matched the scalar reference on 676 type pairs. GitHub runs CPU tests and docs. Buildkite runs the shared
suite through the backend packages. Draft PRs opt into GPU testing with `[only tests]`.
[Tests](test/mxu_workgroup.jl) · [GitHub CI](.github/workflows/ci.yml) · [Buildkite](.buildkite/pipeline.yml)

Offline checks assembled 30 CUDA warp-instruction cases on SM80/SM120 and verified six PTX cases
on SM70/SM75. AMD emitted all eight expected instructions on gfx1100, gfx90a and gfx942 and passed
1,036 fragment-layout checks. Physical AMD validation is pending. The earlier Ada reproducer
passed all 1,280 cases on RTX PRO with `ptxas` 13.5.37.
[AMD hardware handoff](brief_hardware_agents.md) · [Original compiler report](https://github.com/evelyne-ringoot/KernelAbstractions.jl/blob/6c53d05a0ab50d8a410f06a23dbfe2072fbeb0c8/draft_ptxas_issue.md)

## Impact on precompilation, library size and existing kernels

| Metric | `main` | This branch | Change (%) |
| --- | ---: | ---: | ---: |
| Package precompilation | 36.067 s | 37.342 s | +3.54% |
| Package import | 0.852 s | 0.860 s | +0.92% |
| First ordinary kernel launch | 0.432 s | 0.496 s | +15.03% |
| Library source lines | 10,735 | 11,885 | +10.71% |
| Library source size | 404.9 KiB | 459.4 KiB | +13.46% |
| Whole package tree, uncompressed | 0.903 MiB (924.7 KiB) | 1.043 MiB (1,068.5 KiB) | +15.54% |
| KA precompile cache on CPU (`.ji` + `.so`) | 20.55 MiB | 21.18 MiB | +3.07% |

Source counts include comments and blank lines in `src/`, `ext/` and `lib/KernelInterface/src/`.
Of 1,150 net new lines, 733 are in core and 417 in backend extensions (354 CUDA, 63 AMD).
The whole tree also counts tests, examples, docs and repository files, excluding Git metadata and ignored builds.

Fastest times on one CPU core with Julia 1.13.3, alternating fresh processes. The three precompiles
with dependencies already built ranged from 36.07–38.28 s on `main` and 37.34–38.60 s here.
Imports and first launches used six samples each. With a fresh PoCL cache, first launch ranged
from 0.432–0.558 s on `main` and 0.496–0.551 s here.
Five ordinary PoCL kernels and their inspected host launch path produced identical optimized LLVM
after normalizing generated names and addresses. The CUDA adapter is optional. [Latency measurements](perf/latency)

## Shortcomings

- **B200 staging.** A workgroup has one pair of shared A/B panels. A 128×256 output tile with
  256 work-items issues two K16 multiplies per panel. At K=4096 it waits 128 times, seeds C
  once and stores it once. Double buffering could overlap preparation of the next panel.
  Aligned dense operands use 16-byte asynchronous copies. Strided or clipped operands can require
  bounded scalar copies.
  [B200 update](ext/CUDACoreExt.jl)
- **Error recovery.** KA releases B200 tensor memory on completion, a workgroup-wide return or
  a rejected tile. A B200 test reduced one lane’s failure flag, raised on the host and successfully
  retried in the same CUDA context. Independent device validation can run after the MXU kernel.
  A lane that traps while the allocating warp still owns tensor memory can prevent its collective
  release. CUDA requires a process restart after fatal errors such as an illegal address.
  [Workgroup error handling](docs/src/kernels.md#workgroup-participation) ·
  [CUDA error reporting](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TYPES.html)
- **Padding.** On CUDA, an MXU-only launch requesting 48 work-items uses 64 physical lanes and
  preserves the 48 logical indices. A kernel using a group reduction or scan rejects that launch.
  Supply a multiple of 32 so every participating lane has a valid collective slot.

A local callable shadowing an imported `mxu_muladd!` can trigger the missing-workspace diagnostic.
Give the local callable a different name.

## Future extensions

- **Hopper.** `wgmma` needs four-warp participation, shared descriptors and completion.
- **Metal.** Metal.jl exposes opaque 8×8 matrices. KA needs 32-lane uniform loads/stores and
  per-group scratch for clipped or strided views. Verify seeded results, AIR and throughput against
  software on Apple hardware. Metal 4 `matmul2d` is another path.
  [Metal.jl](https://metal.juliagpu.org/stable/usage/kernel_advanced/#SIMD-group-matrices)
- **OpenCL.** Generic OpenCL needs a verified Julia/driver path. Query `cl_khr_cooperative_matrix`
  shapes/types/saturation, request subgroup width, carry opaque fragments through Julia/LLVM and
  verify `OpCooperativeMatrixMulAddKHR` on-device.
  [Khronos](https://www.khronos.org/blog/opencl-cooperative-matrix-extensions-are-here)
- **Intel XMX.** Verify seeded results and native subgroup `dpas` on Max 1550 via oneAPI.jl/Level
  Zero or OpenCL.jl/Intel OpenCL. [Max 1550 handoff](brief_intel_xmx.md)

### Integration with the current PoCL CPU backend

`CPU()` already runs the same `@mxumem`/`mxu_muladd!` kernel in software. Native PoCL fits the
existing storage, update and release hooks. The group stages and publishes collectively while a
CPU worker owns AMX tiles or SME ZA. PoCL needs per-CPU shape/type queries, Julia/LLVM emission
its translator accepts (e.g. cooperative SPIR-V), and convergent per-tile lowering with AMX tile
configuration/OS permission or SME streaming mode/vector length. Verify seeded/clipped results and
native instructions on hardware. XMX uses a separate GPU driver.
[Research](https://github.com/evelyne-ringoot/KernelAbstractions.jl/blob/6c53d05a0ab50d8a410f06a23dbfe2072fbeb0c8/opencl.md#opencl-issue)

## Performance results

**Dense GEMM.** Fastest of 17 launches after five warmups, timed through GPU synchronization.
All three paths compute `C += A * B` on the same resident FP16 inputs with FP32 accumulation.
Each run restores the same seeded C outside the timer. Small integer-valued inputs allow an exact
check of each path’s full output against a CPU reference.

`optimized_matmul!` uses a 16×16 workgroup and keeps C resident across caller-selected
256-wide K panels. Both GPUs use a 64×64 tile with `factor=(2,2)` until all dimensions
reach 4096, then a 128×256 tile with `factor=(4,8)`. B200 stages 128 and 32 K values at
a time for those two shapes. Previous KA uses its 16×16 shared-memory kernel with
the final store changed to `+=`. cuBLAS uses `CUBLAS_COMPUTE_32F` and α=β=1.
[Tensor kernel](examples/tensor_matmul_optimized.jl) ·
[Previous KA kernel](examples/performant_matmul.jl)

Both GPUs used Julia 1.13.3, CUDACore 6.5.1, driver 620.70.06, `ptxas` 13.5.37 and cuBLAS 13.8.0.
Compilation targeted `sm_120a` on RTX PRO 6000 Server Edition and `sm_100a` on B200.
Run `julia --project=/path/to/cuda-env examples/tensor_matmul_benchmark.jl dense` on either GPU.
The environment needs this KA checkout, CUDACore and cuBLAS.
[Benchmark and launch parameters](examples/tensor_matmul_benchmark.jl)

| GPU | Matrix size | cuBLAS (µs) | Previous KA (µs) | KA tensor cores (µs) |
| --- | ---: | ---: | ---: | ---: |
| RTX PRO 6000 Server | 512×512 | 18.5 | 70.4 | 31.3 |
| RTX PRO 6000 Server | 1024×1024 | 27.9 | 382.7 | 78.8 |
| RTX PRO 6000 Server | 1031×1031 | 40.8 | 411.0 | 62.4 |
| RTX PRO 6000 Server | 2048×2048 | 79.0 | 2,898.6 | 377.6 |
| RTX PRO 6000 Server | 4096×4096 | 422.9 | 22,645.0 | 1,352.7 |
| B200 | 512×512 | 20.9 | 59.4 | 25.9 |
| B200 | 1024×1024 | 24.2 | 349.5 | 43.6 |
| B200 | 1031×1031 | 48.1 | 367.7 | 114.4 |
| B200 | 2048×2048 | 45.1 | 2,539.6 | 225.5 |
| B200 | 4096×4096 | 177.7 | 19,720.1 | 588.6 |

**4096×4096 throughput and peak.** All rates are TFLOP/s per GPU (`2N³/time`). Previous KA uses
scalar FP32 fused multiply-adds. KA tensor cores and cuBLAS use dense FP16 with FP32 accumulation.

| GPU | FP32 peak | Dense FP16 tensor peak | Previous KA (% FP32 peak) | KA tensor cores (% tensor peak) | cuBLAS (% tensor peak) |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 Server | 120 | 467.8 | 6.07 (5.1%) | 101.61 (21.7%) | 325.02 (69.5%) |
| B200 | 75 | 2,250 | 6.97 (9.3%) | 233.52 (10.4%) | 773.45 (34.4%) |

Tensor peaks use published dense FP16/FP32 rates. Scalar peaks use NVIDIA’s server specifications per GPU.
[Dense tensor peaks](https://docs.cloud.google.com/compute/docs/gpus#blackwell-architecture) ·
[RTX PRO Server](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/) · [HGX B200](https://www.nvidia.com/en-us/data-center/hgx/)

The B200 result at 4096² exceeds its 75 TFLOP/s scalar FP32 peak. Instruction inspection
confirmed `mma.sync` on RTX PRO and `tcgen05.mma` on B200 at every measured size.
