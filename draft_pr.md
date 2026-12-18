# Workgroup matrix multiply-accumulate

Draft proposal to integrate tensorcores/matrix-multiply-units, so-called MXUs into KA. Summary: abstract the idea that a matmul is happening within a workgroup through a number of warps in sync of a user-selected number of tiles. Padding of tiles and threads is integrated. All matmul-like units, including the CPU AMX and similar, can fit into that structure, provided the hardware-plugins exist (CPU AMX still needs one), demonstrated through integration of several generations of NVIDIA architecture. Library source grows 11.2% by line count over its base, `main` with KernelInterface 0.5. The fastest precompile took 0.65 s longer. Five existing kernels generated identical optimized device LLVM.

This is a first proposal draft tested on RTX PRO 6000 Blackwell Server Edition, B200, Intel Max 1550 and AMD MI210, MI250, MI300X and MI350X (RTX 4060 and H100 testing is pending), but the performance is still underwhelming so work in progress. Also there is probably some more abstractions that can be added at the lowest level in the CUDACoreExt, still reviewing. Discussion, comments, ideas, contributions welcome. A lot of the performance relies on writing the kernel in a parametric way, where parameters (tiles) are then optimized by hardware: users can write generic code, and then without hardware-specific knowledge beyond what a tensorcore is, run a parameter search.


## Proposal

A kernel can compute `C += A * B` in workgroup-local memory and consume C before global store.
Host GEMM cannot access that live tile. For standalone 4096² GEMM, the same portable kernel is
16.7× faster than previous KA on RTX PRO and 34.6× on B200, reaching 31% and 28% of cuBLAS
throughput respectively. On one stack of an Intel Max 1550 it is 24.2× faster than previous KA
and 1.80× faster than oneMKL's FP32 GEMM, launched with `tile=(128,128), factor=(4,2)`. [Shared C example](examples/tensor_matmul_shared.jl) · [Measurements](#performance-results)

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

The same 64³ FP16→FP32 declaration selects different instructions on two Blackwell GPUs and on Intel Max 1550.

- **RTX PRO.** KA assigns output pieces to eight warps. Each traverses K using `mma.sync`.
  `factor=(p,q[,d])` groups instructions within the declared shape. Scalar fallback reuses the
  schedule and warns once per device/type pair. Unsupported pairs error. FP32 retains full precision.
- **B200 SM100a/f.** One workspace reserves shared A/B panels and tensor memory (TMEM) for C.
  Sets of four warps seed and export C. One work-item issues the K16 multiplies for each panel
  and waits before the group reuses it. The 64³ declaration needs at least four warps.
  An 8×8 launch or multiple workspaces select warp MMA.
- **Max 1550 (Xe-HPC).** Each 16-lane sub-group issues `dpas` on an 8×16×16 fragment. A lane
  holds its column of A, B and C, and KA's 32-lane unit is two sub-groups that share A.
  Aligned dense A and B take one vector load per register. Clipped, strided or odd-height
  operands keep KA's checked scalar reads. Workspace kernels request the 16 lanes with
  KernelInterface 0.5's `sub_group_size`. [Dependencies](#dependencies)

KA implements the inner K loop and bounds checks. The caller controls when to load and publish C.
A register adapter supplies shapes, lane layouts, register types and a multiply. KA builds
native vector registers directly from those layouts. For a native instruction it chooses the
reads once per K loop: when every step lies inside A and B they skip the bounds checks, and a
register that is a column of dense device memory is one vector load. Clipped tiles, partial
steps and the software path keep the zero-filling reads. The B200 panel copies take their address and stride from the same function. AMD uses one layout for A rows and B
columns. B200 also supplies shared panels, tensor-memory transfers and
their fences. Both paths use the same coordinates to load and store C.
[CUDA source](ext/CUDACoreExt.jl) · [Intel source](ext/oneAPIExt.jl) · [Backend hooks](docs/src/implementations.md)

FP16 warp instructions cover four 8×8×4 products on Volta, 16×8×8 on Turing, and 16×8×16
on Ampere through Hopper. AMD supports RDNA3 WMMA and MI200/MI300/MI350 MFMA.
[Dependencies](#dependencies)
[AMD handoff](brief_hardware_agents.md) · [Prototype decisions](MXU.md)

### Testing

Julia 1.13.3 passed the package suite (2,997 CPU back-end checks) and the docs build at `f871fd5`.
The resident API passed 127 workgroup checks on PoCL, 134 on Max 1550 and 289 on B200, covering seeded
edges, all eight memory placements and aligned views inside NaN-filled parents. RTX PRO passed 196
before those three view checks and the whole-block reads were added, so it needs a rerun.
[H100 handoff](brief_h100.md) Per-element counters confirmed one
C read and one write across 16 caller-selected B200 panels, and zero accesses for empty K
in the optimized kernel. On Max 1550 the driver's assembly shows `dpas.8x8` in the public kernel,
and 115 swept workgroup, tile and factor combinations matched the CPU exactly at 4096², again on KernelInterface 0.5.
PoCL's software selection matched the scalar reference on 676 type pairs. GitHub runs CPU tests and docs. Buildkite runs the shared
suite through the backend packages. Draft PRs opt into GPU testing with `[only tests]`.
[Tests](test/mxu_workgroup.jl) · [GitHub CI](.github/workflows/ci.yml) · [Buildkite](.buildkite/pipeline.yml)

Offline checks assembled 30 CUDA warp-instruction cases on SM80/SM120 and verified six PTX cases
on SM70/SM75. AMD emitted all eight expected instructions on gfx1100, gfx90a and gfx942 and passed
1,036 fragment-layout checks. On hardware, MI210 and MI250 (`gfx90a`), MI300X (`gfx942`) and MI350X (`gfx950`)
each passed 138 workgroup checks and the ROCm CI target, and the public kernel emitted `v_mfma_` for FP16, BF16 and FP32
inputs with the seeded product exact. All used Julia 1.13.4 and AMDGPU.jl 2.13.1 with its downloaded ROCm 10.2.1
(2026-12-15, [AMDGPU.jl#1284](#dependencies) at `5df55af` plus the BF16 and FP32 methods it has since gained). MI250 and
MI350X passed again on the PR's `faef774` unchanged. MI210 and MI300X are queued for it. With the software path the
same devices passed 123. No RDNA 3 card has run. The earlier Ada reproducer
passed all 1,280 cases on RTX PRO with `ptxas` 13.5.37.
[AMD hardware handoff](brief_hardware_agents.md) · [Original compiler report](https://github.com/evelyne-ringoot/KernelAbstractions.jl/blob/6c53d05a0ab50d8a410f06a23dbfe2072fbeb0c8/draft_ptxas_issue.md)

## Dependencies

This branch builds on one open KernelAbstractions PR and calls functions from two backend PRs that are
merged but not released. It does not load with the released backend packages. Only the Max 1550 has run
the combination below. The NVIDIA and AMD results predate it and used KernelInterface 0.4.

**KernelInterface 0.5: [KernelAbstractions.jl#990](https://github.com/JuliaGPU/KernelAbstractions.jl/pull/990)** at `8a32765`,
merged into this branch. A kernel requests a sub-group width with `sub_group_size = W`, for a `W` in
`KI.sub_group_sizes(backend)`, and `KI.sub_group_size(backend)` is gone. The merge changes three places.

- `src/backend_launch.jl`, lines 78–79 and the three calls on lines 185, 188 and 212. The PR's helper also
  takes the launch, because this branch's compiler options depend on it.

  ```julia
  with_kernel_options(compile, kernel, args...)            # in the PR, calls compiler_options(kernel)
  with_kernel_options(compile, kernel, launch, args...)    # here, calls compiler_options(kernel, launch)
  ```

- `src/mxu_workgroup.jl`, line 57. A unit spans the width the backend suggests, which is the previous
  width on every backend. The shared suite, the core tests and the benchmark example change the same way.

  ```julia
  width = KI.supports_subgroups(backend) ? KI.sub_group_size(backend) : 32   # KernelInterface 0.4
  width = first((KI.sub_group_sizes(backend)..., 32))                         # KernelInterface 0.5
  ```

- `ext/oneAPIExt.jl`, line 23. `KI.sub_group_size(b)` becomes `first(KI.sub_group_sizes(b))`: the 32-lane
  unit stays, and line 39 still asks for the 16 lanes of `dpas`.

Every backend package needs its `tb/ki-0.5` branch, and so do GPUArrays.jl and AcceleratedKernels.jl.
The PR's last commit points `.buildkite/pipeline.yml` at them. Those branches predate the two merges
below, so Intel and AMD need `main` merged with `tb/ki-0.5`.

**Intel: [oneAPI.jl#815](https://github.com/JuliaGPU/oneAPI.jl/pull/815)**, merged into oneAPI.jl's `main` as
`e6b6aa9`. This branch uses `main` at `7638c9a` merged with `tb/ki-0.5` at `4d7028c`. No source edit.
[Intel source](ext/oneAPIExt.jl) uses its `sub_group_f16_f16_matrix_mad_k16` and `subgroup_matrix_shapes`.

- The merge has one conflict, in `Project.toml`: keep `main`'s `[weakdeps]` and `[extensions]` and the
  branch's `[sources]`.
- Both earlier edits are gone. `main` admits the system driver of these results, build 33578, and
  KernelInterface 0.5 accepts the request for 16 lanes.
- To run Intel: line 254 of `.buildkite/pipeline.yml` develops oneAPI.jl from `tb/ki-0.5`, which lacks the PR.
  Point it at a branch holding the merge.
- No release has the PR: the latest is 2.11.0. `oneAPI = "2"` on line 80 of `Project.toml` needs the
  first release that has it and KernelInterface 0.5.

**AMD: [AMDGPU.jl#1284](https://github.com/JuliaGPU/AMDGPU.jl/pull/1284)**, merged into AMDGPU.jl's `main` as
`9f6f54b`. This branch needs `main` at `75a860b` merged with `tb/ki-0.5` at `187724b`. No source edit, and
the merge has no conflict.
[AMD source](ext/AMDGPUExt.jl) calls its `MFMA_CDNA.mma` for every MFMA multiply: FP16, BF16 and FP32 inputs.
The PR's lane layouts equal KA's. No AMD GPU has run the merge: MI250 and MI350X ran the PR's last
commit `faef774`, whose MFMA source equals the merged one, on KernelInterface 0.4. [Results](#testing)

- To run AMD: lines 147 and 307 of `.buildkite/pipeline.yml` develop AMDGPU.jl from `tb/ki-0.5`, which lacks the PR.
  Point them at a branch holding the merge, as the [AMD brief](brief_hardware_agents.md) does.
- No release has the PR: the latest is 2.13.1. `AMDGPU = "2"` on line 54 of `Project.toml` needs the
  first release that has it and KernelInterface 0.5.

**NVIDIA: CUDA.jl's `tb/ki-0.5`** at `b4c8e14`, unchanged. [CUDA source](ext/CUDACoreExt.jl) needs nothing
else from it. No NVIDIA GPU has run this branch on it. [H100 handoff](brief_h100.md)

## Impact on precompilation, library size and existing kernels

| Metric | `main` with #990 | This branch | Change (%) |
| --- | ---: | ---: | ---: |
| Package precompilation | 25.52 s | 26.16 s | +2.54% |
| Package import | 3.62 s | 3.66 s | +1.13% |
| First ordinary kernel launch | 1.490 s | 1.442 s | −3.22% |
| Library source lines | 10,869 | 12,091 | +11.24% |
| Library source size | 412.3 KiB | 471.1 KiB | +14.28% |
| Whole package tree, uncompressed | 0.927 MiB (948.9 KiB) | 1.099 MiB (1,125.5 KiB) | +18.61% |
| KA precompile cache on CPU (`.ji` + `.so`) | 20.93 MiB | 21.69 MiB | +3.59% |

The base is this branch's merge-base with `main` plus [#990](#dependencies), so the table shows this PR's own cost.
Source counts include comments and blank lines in `src/`, `ext/` and `lib/KernelInterface/src/`.
Of 1,222 net new lines, 802 are in core and 420 in backend extensions (328 CUDA, 57 AMD, 35 Intel).
The whole tree also counts tests, examples, docs and repository files, excluding Git metadata and ignored builds.

Timings are the fastest of three fresh processes on one core of a Stampede3 Skylake node with Julia 1.13.3,
alternating between the two trees at `f871fd5`. Import and first launch differ by less than their spread between runs.
An earlier comparison with `main`, before the Intel extension, the whole-block reads and #990, measured a first
launch of 0.432–0.558 s on `main` and 0.496–0.551 s on the branch with a fresh PoCL cache. Five ordinary PoCL
kernels and their inspected host launch path produced identical optimized LLVM then, after normalizing generated
names and addresses. The CUDA adapter is optional. [Latency measurements](perf/latency)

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

- **Max 1550 operand reads.** Vector loads need dense FP16 operands with 4-byte aligned columns
  and K panels in multiples of 16. An odd row count, a strided view or a clipped edge tile uses
  checked scalar reads: 1031² takes 1,420 µs against 259 µs at 1024² with the same launch.
  C is seeded and stored element by element. The software path keeps its bounds checks:
  without them Intel's compiler failed to build an Int32 kernel (undefined 64-bit `__spirv_IAddCarry`).
  With the oneAPI.jl revision this depends on, the driver's code for one kernel grew from 4,779 to
  4,948 instructions with either extension. On KernelInterface 0.4, 512² with the tuned launch took
  157 µs, against 153 µs with the previous extension on that branch and 151 µs on oneAPI.jl 2.11.
  4096² is unchanged. [Intel source](ext/oneAPIExt.jl)

A local callable shadowing an imported `mxu_muladd!` can trigger the missing-workspace diagnostic.
Give the local callable a different name.

## Future extensions

- **Hopper.** `wgmma` needs four-warp participation, shared descriptors and completion.
- **Metal.** Apple GPUs run MXU kernels in software today. [Integration with Metal](#integration-with-metal)
- **OpenCL.** Generic OpenCL needs a verified Julia/driver path. Query `cl_khr_cooperative_matrix`
  shapes/types/saturation, request subgroup width, carry opaque fragments through Julia/LLVM and
  verify `OpCooperativeMatrixMulAddKHR` on-device.
  [Khronos](https://www.khronos.org/blog/opencl-cooperative-matrix-extensions-are-here)
- **Intel XMX.** Max 1550 runs FP16→FP32 `dpas` through oneAPI.jl. Int8 and BF16 variants,
  8-lane Arc devices, unaligned vector loads, vector C transfers and OpenCL.jl/Intel OpenCL
  remain. [Intel source](ext/oneAPIExt.jl) · [Operand layout](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroup_matrix_multiply_accumulate.html) · [SPIR-V instruction](https://github.khronos.org/SPIRV-Registry/extensions/INTEL/SPV_INTEL_subgroup_matrix_multiply_accumulate.html)

### Integration with the current PoCL CPU backend

`CPU()` already runs the same `@mxumem`/`mxu_muladd!` kernel in software. Native PoCL fits the
existing storage, update and release hooks. The group stages and publishes collectively while a
CPU worker owns AMX tiles or SME ZA. PoCL needs per-CPU shape/type queries, Julia/LLVM emission
its translator accepts (e.g. cooperative SPIR-V), and convergent per-tile lowering with AMX tile
configuration/OS permission or SME streaming mode/vector length. Verify seeded/clipped results and
native instructions on hardware. XMX uses a separate GPU driver.
[Research](https://github.com/evelyne-ringoot/KernelAbstractions.jl/blob/6c53d05a0ab50d8a410f06a23dbfe2072fbeb0c8/opencl.md#opencl-issue)

### Integration with Metal

`MetalExt` only sets `fold_threshold`, so `mxu_shapes` is empty and Metal uses the software path.
Metal.jl already exposes the instruction: an 8×8×8 Float32 multiply-accumulate on SIMD-group
matrices, issued by all 32 lanes of a SIMD group on Apple7 (M1) and later. KernelInterface
reports the linear, independent sub-groups it needs.

The fragment is opaque: Metal.jl owns its registers and its lane mapping. A Metal adapter
therefore specializes the transfers, as B200 does, where a register adapter describes a lane layout.

| Hook | Metal |
| --- | --- |
| `mxu_shapes` | `((8, 8, 8),)` for Float32→Float32 when the device, a 32-lane SIMD group and the installed Metal.jl provide it. Otherwise `()`. |
| `mxu_storage` | One 8×8 scratch tile per SIMD group in threadgroup memory, 256 bytes each. Metal needs its size at compile time: `mxu_storage(cfg, Val(items))` receives the static workgroup size. |
| Loading A and B | `simdgroup_load` from the `MtlDeviceArray` when the whole tile lies inside dense memory of the same element type. Core already makes this choice once per K loop. A clipped, strided or converted tile is first copied to scratch with KA's zero-filling reads. |
| `mxu_load_c`, `mxu_store!` | `simdgroup_load` and `simdgroup_store`, through scratch at an edge so that only valid elements of C are written. |
| `mxu_muladd` | `muladd(a, b, c)`. |

Every lane of a SIMD group must take the same path, with a SIMD-group barrier between writing
and reading scratch. KA's cooperative copy fills a shared matrix with the whole workgroup today
and would need a per-group form. Metal.jl's `muladd` takes three fragments of one element type,
so mixed precision needs a conversion strategy before `mxu_shapes` advertises it.

To establish support, run the shared suite with `MetalBackend` on Apple7 or newer, including
one and several SIMD groups per workgroup and a padded request such as 33 work-items. Confirm
the multiply-accumulate in the generated AIR and compare a full-tile and an edge-heavy case with
software. None of this has run on Apple hardware.

Metal 4's `matmul2d` is a second possible adapter. [Metal.jl#1233](https://github.com/JuliaGPU/Metal.jl/pull/1233)
lets it read `@Const` matrices and unit-range views, which covers A and B, including FP16 inputs
with FP32 accumulation and clipped tiles. An adapter would still need to create the cooperative
accumulator from element types alone, because KA seeds C before it sees a tile of A or B.
[Metal.jl matrices](https://metal.juliagpu.org/stable/api/kernel/#SIMD-group-matrices) · [Metal.jl GEMM](https://github.com/JuliaGPU/Metal.jl/blob/main/src/gemm.jl) · [Apple feature tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf) · [Metal 4 example](https://developer.apple.com/documentation/metal/running-inline-ml-operations-in-a-shader-with-metal-4) · [Original proposal](https://github.com/evelyne-ringoot/KernelAbstractions.jl/blob/6c53d05a0ab50d8a410f06a23dbfe2072fbeb0c8/metal_integration.md) · [Tests](test/mxu_workgroup.jl)

## Performance results

Dense `C += A * B` on resident FP16 inputs with FP32 accumulation, computed by the vendor's GEMM,
by previous KA and by this PR's tensor kernel.

### Run parameters

**Timing.** Fastest of 17 launches after five warmups, timed through GPU synchronization. Each run
restores the same seeded C outside the timer. Small integer-valued inputs allow an exact check of
each path’s full output against a CPU reference.

**Kernels.** The tensor kernel is `optimized_matmul!`, which keeps C resident across caller-selected
256-wide K panels. Previous KA is its 16×16 shared-memory kernel with the final store changed to `+=`.
The vendor GEMM is cuBLAS with `CUBLAS_COMPUTE_32F` and α=β=1 on NVIDIA. oneMKL and AMDGPU.jl's
rocBLAS have no FP16 GEMM, so on Intel and AMD it multiplies the same values in FP32.
[Tensor kernel](examples/tensor_matmul_optimized.jl) · [Previous KA kernel](examples/performant_matmul.jl) ·
[Benchmark](examples/tensor_matmul_benchmark.jl)

**Launch parameters.** The example's defaults are a 16×16 workgroup with a 64×64 tile and
`factor=(2,2)` until all dimensions reach 4096, then a 128×256 tile and `factor=(4,8)`. They were
tuned on NVIDIA, where B200 stages 128 and 32 K values at a time for the two shapes. Every number
uses the defaults, except these rows, which use the fastest parameters of a sweep at 4096²:

| GPU | Matrix sizes | `workgroupsize` | `tile` | `factor` |
| --- | --- | --- | --- | --- |
| Max 1550 | 1031², 2048², 4096² | `(16, 16)` | `(128, 128)` | `(4, 2)` |
| MI210, MI250, MI300X | 4096² | `(16, 16)` | `(128, 64)` | `(4, 2)` |
| MI350X | 4096² | `(8, 8)` | `(64, 64)` | `(4, 4)` |

They are keywords of the unchanged example:

```julia
optimized_matmul!(backend, C, A, B; workgroupsize = (16, 16), tile = (128, 128), factor = (4, 2))
```

A factor counts native fragments: 16×8 outputs on NVIDIA, 8×32 on Max 1550 and 16×16 on AMD.

- **Max 1550.** The factor decides. Of 115 swept combinations, all exact, the four fastest use
  `(4,2)` and stay within 2% across 128×128 to 256×256 tiles and 16×16 to 32×32 workgroups. The
  best other factor is 20% slower. `(4,8)` keeps 32 C fragments per sub-group, about 256 registers
  where the device has 128, so C spills at every K step. `(4,2)` keeps 8 fragments in 64 registers.
  The defaults reach 13.41 TFLOP/s at 4096² (3.2% of the tensor peak).
- **AMD.** Of 350 swept combinations, all exact, the fastest cover the tile exactly with the
  wavefronts of a workgroup times the factor. MI350X runs one wavefront per 64×64 tile, and takes
  1,002.8 µs with the parameters of the other three. The defaults are about 2× slower at 4096²:
  18.26, 17.61, 64.20 and 86.17 TFLOP/s on MI210, MI250, MI300X and MI350X.

**Software and revisions.** Only the Max 1550 has run since this branch moved to KernelInterface 0.5.
[Dependencies](#dependencies)

| GPU | Software | KA revision |
| --- | --- | --- |
| RTX PRO 6000 Server | Julia 1.13.3, CUDACore 6.5.1, driver 620.70.06, `ptxas` 13.5.37, cuBLAS 13.8.0, target `sm_120a` | before the whole-block reads |
| B200 | Julia 1.13.3, CUDACore 6.6.0, driver 620.70.06, `ptxas` 13.5.79, cuBLAS 13.11.0, target `sm_100a` | `2688230` with the B200 reductions, 2026-12-14, faster of two runs |
| Max 1550, one stack | Julia 1.13.3, oneAPI.jl `main` at `7638c9a` merged with `tb/ki-0.5`, GPUCompiler 2.31.0, oneMKL 2026.2.0, the system's Intel compute runtime 25.18.33578 with IGC 2.11.37 | `f871fd5`, 2026-12-18, second of two runs |
| MI210, MI250, MI300X, MI350X | Julia 1.13.4, AMDGPU.jl 2.13.1 (#1284 at `5df55af` plus the BF16 and FP32 methods it has since gained), GPUCompiler 2.29.0, AMDGPU.jl's downloaded ROCm 10.2.1 with HIP 7.17 and rocBLAS 5.8.0 | `0dc14c8` with the corrected device match, 2026-12-15 |

One Level Zero device is one of the Max 1550's two stacks: 64 Xe-cores with 512 XMX engines. One
MI250 device is one of the card's two dies. On `faef774` the AMD defaults measured within 6% of
these results on MI350X and 1% on MI250. On NVIDIA run
`julia --project=/path/to/cuda-env examples/tensor_matmul_benchmark.jl dense` in an environment with
this KA checkout, CUDACore and cuBLAS. That mode calls cuBLAS and does not cover oneAPI or AMDGPU
yet: there the same procedure ran with `oneArray` and `ROCArray` inputs.

### Timings and share of peak

A rate is `2N³/time`. Previous KA uses scalar FP32 fused multiply-adds, so its share is of the FP32
peak. The vendor GEMM and the tensor kernel are compared with the dense FP16 tensor peak.
[Peak rates](#peak-rates)

| GPU | Matrix | Vendor GEMM (µs) | Previous KA (µs) | KA tensor cores (µs) | Vendor GEMM (% tensor peak) | Previous KA (% FP32 peak) | KA tensor cores (% tensor peak) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 Server | 512×512 | 18.5 | 70.4 | 31.3 | 3.1% | 3.2% | 1.8% |
| RTX PRO 6000 Server | 1024×1024 | 27.9 | 382.7 | 78.8 | 16.5% | 4.7% | 5.8% |
| RTX PRO 6000 Server | 1031×1031 | 40.8 | 411.0 | 62.4 | 11.5% | 4.4% | 7.5% |
| RTX PRO 6000 Server | 2048×2048 | 79.0 | 2,898.6 | 377.6 | 46.5% | 4.9% | 9.7% |
| RTX PRO 6000 Server | 4096×4096 | 422.9 | 22,645.0 | 1,352.7 | 69.5% | 5.1% | 21.7% |
| B200 | 512×512 | 19.1 | 52.8 | 24.2 | 0.62% | 6.8% | 0.49% |
| B200 | 1024×1024 | 21.5 | 335.1 | 42.7 | 4.4% | 8.5% | 2.2% |
| B200 | 1031×1031 | 45.0 | 351.3 | 110.1 | 2.2% | 8.3% | 0.88% |
| B200 | 2048×2048 | 35.8 | 2,501.7 | 210.8 | 21.3% | 9.2% | 3.6% |
| B200 | 4096×4096 | 157.7 | 19,633.7 | 567.1 | 38.7% | 9.3% | 10.8% |
| Max 1550, one stack | 512×512 | 57.9 | 151.4 | 130.2 | 1.1% | 6.8% | 0.49% |
| Max 1550, one stack | 1024×1024 | 142.0 | 1,099.3 | 199.3 | 3.6% | 7.5% | 2.6% |
| Max 1550, one stack | 1031×1031 | 172.8 | 1,268.0 | 1,419.6 | 3.0% | 6.6% | 0.37% |
| Max 1550, one stack | 2048×2048 | 732.7 | 9,013.1 | 520.6 | 5.6% | 7.3% | 7.9% |
| Max 1550, one stack | 4096×4096 | 5,397.4 | 72,750.7 | 3,000.6 | 6.1% | 7.2% | 10.9% |
| MI210 | 512×512 | 40.2 | 92.8 | 63.7 | 3.7% | 12.8% | 2.3% |
| MI210 | 1024×1024 | 91.9 | 529.6 | 141.5 | 12.9% | 17.9% | 8.4% |
| MI210 | 1031×1031 | 114.1 | 560.0 | 210.8 | 10.6% | 17.3% | 5.7% |
| MI210 | 2048×2048 | 486.8 | 3,958.6 | 758.5 | 19.5% | 19.2% | 12.5% |
| MI210 | 4096×4096 | 3,510.7 | 37,897.0 | 3,598.8 | 21.6% | 16.0% | 21.1% |
| MI250, one die | 512×512 | 43.2 | 97.0 | 64.7 | 3.4% | 12.2% | 2.3% |
| MI250, one die | 1024×1024 | 93.7 | 543.0 | 145.6 | 12.7% | 17.5% | 8.1% |
| MI250, one die | 1031×1031 | 115.3 | 574.3 | 224.3 | 10.5% | 16.9% | 5.4% |
| MI250, one die | 2048×2048 | 505.6 | 4,042.1 | 773.6 | 18.8% | 18.8% | 12.3% |
| MI250, one die | 4096×4096 | 3,626.5 | 38,077.3 | 3,704.3 | 20.9% | 16.0% | 20.5% |
| MI300X | 512×512 | 24.9 | 36.5 | 39.8 | 0.82% | 4.5% | 0.52% |
| MI300X | 1024×1024 | 40.4 | 155.5 | 63.0 | 4.1% | 8.5% | 2.6% |
| MI300X | 1031×1031 | 48.7 | 162.5 | 93.4 | 3.4% | 8.3% | 1.8% |
| MI300X | 2048×2048 | 198.0 | 1,064.4 | 239.4 | 6.6% | 9.9% | 5.5% |
| MI300X | 4096×4096 | 1,207.2 | 9,865.3 | 907.6 | 8.7% | 8.5% | 11.6% |
| MI350X | 512×512 | 21.2 | 35.1 | 32.6 | 0.55% | 5.3% | 0.36% |
| MI350X | 1024×1024 | 34.6 | 179.0 | 46.4 | 2.7% | 8.3% | 2.0% |
| MI350X | 1031×1031 | 48.8 | 194.7 | 109.0 | 2.0% | 7.8% | 0.87% |
| MI350X | 2048×2048 | 177.8 | 1,243.2 | 236.3 | 4.2% | 9.6% | 3.2% |
| MI350X | 4096×4096 | 1,187.7 | 9,750.0 | 864.8 | 5.0% | 9.8% | 6.9% |
| H100 | all | pending | pending | pending | pending | pending | pending |

- **H100** is not measured yet. It runs on a separate cluster. [H100 handoff](brief_h100.md)
- **Instructions.** Inspection confirmed `mma.sync` on RTX PRO, `tcgen05.mma` on B200 and the
  16×16×16 FP16 MFMA on the AMD GPUs at every measured size, and `dpas.8x8` on Max 1550.
- **Above the FP32 peak.** At 4096² the tensor kernel reaches 242 TFLOP/s on B200 and
  45.80 TFLOP/s on Max 1550, where the FP32 peaks are 75 and 26.2 TFLOP/s.
- **FP32 vendor GEMMs.** oneMKL reaches 97% of the Max 1550's FP32 peak at 4096². rocBLAS runs
  FP32 MFMA, whose peak on MI210 is 45.3 TFLOP/s.
- **KernelInterface 0.5 at small sizes.** Only the Max 1550 rows include it. With #990, constructing
  a kernel whose workgroup size is a run-time value takes 8.4 µs instead of 0.9 µs, for ordinary
  kernels too. The example constructs its kernel on every call: 512² went from 120 to 130 µs
  and 1024² from 193 to 199 µs. From 2048² the timings stay within the spread between runs.
  [Dependencies](#dependencies)

### Peak rates

| GPU | FP32 peak (TFLOP/s) | Dense FP16 tensor peak (TFLOP/s) |
| --- | ---: | ---: |
| RTX PRO 6000 Server | 120 | 467.8 |
| B200 | 75 | 2,250 |
| Max 1550, one stack | 26.2 | 419.4 |
| MI210 | 22.6 | 181.0 |
| MI250, one die | 22.6 | 181.0 |
| MI300X | 163.4 | 1,307.4 |
| MI350X | 144.2 | 2,300 |
| H100 | 67 | 989.5 |

NVIDIA's tensor peaks are published dense FP16/FP32 rates, and its FP32 peaks are the server
specifications per GPU. The H100 tensor peak is half of NVIDIA's 1,979 TFLOP/s, which assumes sparsity.
[Dense tensor peaks](https://docs.cloud.google.com/compute/docs/gpus#blackwell-architecture) ·
[RTX PRO Server](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/) · [HGX B200](https://www.nvidia.com/en-us/data-center/hgx/) · [H100](https://www.nvidia.com/en-us/data-center/h100.html)

Intel publishes no TFLOP/s rate for Max 1550. Its peaks here are derived per stack from Intel's
per-Xe-core rates, 4,096 FP16 XMX and 256 FP32 vector operations per cycle, times 64 Xe-cores
and the 1.6 GHz maximum clock.
[Xe-core rates](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2024-2/intel-xe-gpu-architecture.html) ·
[Max 1550](https://www.intel.com/content/www/us/en/products/sku/232873/intel-data-center-gpu-max-1550/specifications.html)

AMD's peaks are its published vector FP32 and dense FP16 matrix rates per GPU, halved for one die of an MI250.
[MI210](https://www.amd.com/content/dam/amd/en/documents/instinct-business-docs/product-briefs/instinct-mi210-brochure.pdf) ·
[MI250](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instinct-mi200-datasheet.pdf) · [MI300X](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf) · [MI350X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html)
