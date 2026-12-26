# Workgroup matrix multiply-accumulate

Draft proposal to integrate tensorcores/matrix-multiply-units, so-called MXUs into KA. Summary: abstract the idea that a matmul is happening within a workgroup through a number of warps in sync of a user-selected number of tiles. Padding of tiles and threads is integrated. All matmul-like units, including the CPU AMX and similar, can fit into that structure, provided the hardware-plugins exist (CPU AMX still needs one), demonstrated through integration of several generations of NVIDIA architecture. Library source grows 11.6% by line count. The fastest precompile took 0.56 s longer than `main`. Five existing kernels generated identical optimized device LLVM.

This is a first proposal draft tested on RTX PRO 6000 Blackwell Server Edition, RTX 4060 Laptop, B200, H100 NVL and SXM, H200, Intel Max 1550 and AMD MI210, MI250, MI300X and MI350X, but the performance is still underwhelming so work in progress. The API is still under review and construction. The existing hardware integrations can be extended with more instructions: see the [instruction coverage](#instruction-coverage-of-the-backend-packages) and the [AMDGPU.jl branch](https://github.com/evelyne-ringoot/AMDGPU.jl/tree/er/mfma-cdna-extensions) that wraps 19 MFMA instructions. Discussion, comments, ideas, contributions welcome. A lot of the performance relies on writing the kernel in a parametric way, where parameters (tiles) are then optimized by hardware: users can write generic code, and then without hardware-specific knowledge beyond what a tensorcore is, run a parameter search.

## Proposal

A kernel declares a matrix product for its whole workgroup and accumulates `C += A * B` with the
device's matrix instructions. C can stay inside the workgroup across several pairs of A and B,
and the kernel can use it before it is stored. A host GEMM cannot reach that live tile.
[Shared C example](examples/tensor_matmul_shared.jl) · [Supported hardware](#hardware-and-testing) · [Measurements](#performance-results)

```julia
using KernelAbstractions
using KernelAbstractions: mxu_load!, mxu_muladd!, mxu_store!

@kernel function accumulate_tile!(C, @Const(A), @Const(B))
    a, b, c = @mxumem (Float16, Float32) (64, 64, 8)
    @uniform begin
        mxu_load!(c, C)
        for k in 1:8:size(A, 2)
            ks = k:min(k + 7, size(A, 2))
            mxu_load!(a, view(A, :, ks))
            mxu_load!(b, view(B, ks, :))
            mxu_muladd!(c, a, b)
        end
        mxu_store!(C, c)
    end
end

backend, group = CPU(), (16, 16)
A, B = ones(Float16, 64, 70), ones(Float16, 70, 64)
C = fill(2.0f0, 64, 64)
accumulate_tile!(backend, group)(C, A, B; ndrange=group)
synchronize(backend)
@assert all(==(72.0f0), C)
```

- `a, b, c = @mxumem (TA, TC) (M, N, K)` declares three work areas for the whole workgroup:
  an `M×K` block of A, a `K×N` block of B and an `M×N` block of C. Inputs are read as `TA` and
  accumulated in `TC`. `K` is the step the user chooses; the backend fills it with instruction
  steps or zero padding.
- `mxu_load!` puts a region into an area, `mxu_muladd!(c, a, b)` adds `a * b` to `c`, and
  `mxu_store!(C, c)` writes C back. The user picks every region and how many steps to
  accumulate before storing C. Before overwriting a loaded region, call `mxu_synchronize(a, b)`.
- `mxu_shape(c)` is the declared tile. Within a workgroup, `mxu_width`, `mxu_index` and
  `mxu_count` give the threads per unit, the 1-based unit index and the unit count.
- **Software.** Where the device has no matrix instruction for the requested types, the same
  kernel runs in software. Every work-item computes its part of C in Julia, and KA warns once
  per device and type pair. `CPU()` and Metal run this way today. An unsupported precision is
  an error at launch.
- **Registers.** KA's extensions give the 32-bit registers one work-item can use on AMD, NVIDIA
  and Intel GPUs. KA warns when a launch's work-items need more than twice as many for A, B
  and C, because such a kernel spills and compiles slowly.
- **Compile time.** Julia compiles the reads and writes of a unit's pieces once, marked
  `@late_inline`, and LLVM inlines them into every piece. Software pieces keep Julia's inlining,
  which PoCL vectorizes better. The hook that has LLVM inline them belongs in GPUCompiler and lives
  in KA until then.

## Technical integration

Three parties share the work.
[Contract](docs/src/kernels.md) · [Backend hooks](docs/src/implementations.md) · [Prototype decisions](MXU.md)

- **The user** chooses the output rectangle, each pair of A and B regions, and when C is loaded
  and stored. Each region can be global or shared. All work-items participate under `@uniform`.
  Keep C disjoint from A and B, and synchronize shared producers.
  [Multi-workgroup example](examples/tensor_matmul_optimized.jl)
- **KA** runs the inner K loop and covers the declared tile with the backend's instructions.
  For A `(m,k)` and B `(k,n)` it checks that C is `(m,n)` and `m≤M, n≤N, k≤K` before writing.
  Short inputs read as zero, only valid C is stored, and an empty K contributes nothing. It
  builds the native registers from the adapter's layouts. A region of A or B that fills the
  declared block is read after one size check per load, or none under `@inbounds`, and a
  register that is a column of dense device memory is one vector load. The workgroup size must be known at construction or through
  `workgroupsize=`, because the launch selects the device's workspace.
- **A backend adapter** supplies shapes, lane layouts, register types and a multiply. B200 also
  supplies shared panels, tensor-memory transfers and their fences.

Three sizes are involved. A `(16,16)` launch has 256 work-items. They share one declared
product, such as `(64,64,64)`. The backend covers it with its own instructions, listed under
[Hardware and testing](#hardware-and-testing). What each device adds:

- **NVIDIA warps.** KA assigns output pieces to the warps, eight for a `(16,16)` launch. Each
  traverses K. `factor=(p,q[,d])` groups instructions within the declared shape.
  [CUDA source](ext/CUDACoreExt.jl)
- **B200.** One workspace reserves shared A/B panels and tensor memory (TMEM) for C. Sets of
  four warps seed and export C, and one work-item issues the multiplies of each panel. It needs
  at least four warps. An 8×8 launch or several workspaces select the warp instructions.
- **Max 1550.** A lane holds its column of A, B and C, and KA's 32-lane unit is two sub-groups
  that share A. The kernel requests the 16 lanes of `dpas` as a compiler option, which needs one
  of two changes outside this branch, and 256 registers per thread for workgroups of up to 512
  work-items, which needs oneAPI.jl#847. Of the shapes oneAPI.jl reports, which oneAPI.jl#848 extends
  to 1, 2 and 4 rows, it uses the 8-row one. [Intel source](ext/oneAPIExt.jl) · [Dependencies](#dependencies)
- **AMD.** A lane holds four consecutive rows of one column of C, and one layout serves the
  rows of A and the columns of B. The adapter is a five-row table of instruction family, types,
  K and register type, shared by MFMA and RDNA 3's WMMA. [AMD source](ext/AMDGPUExt.jl)
- **Software.** Each lane computes its outputs from the supplied matrices on the same schedule,
  without shared scratch. On NVIDIA, FP32 runs this way and keeps full precision.

## Hardware and testing

Shapes are M×N×K of one instruction. Devices that are not listed run in software, including MI100.
[Every shape](docs/src/kernels.md) · [Suite](test/mxu_workgroup.jl) · [Instructions that exist but are not registered](#instruction-coverage-of-the-backend-packages)

| Hardware | Instruction | Inputs → accumulator, shape | Instruction comes from | Workgroup checks passed |
| --- | --- | --- | --- | --- |
| NVIDIA, compute capability 7.0 and later | `mma.sync`, per warp | FP16 → FP32 or FP16: four 8×8×4 (7.0), 16×8×8 (7.5), 16×8×16 (8.0). From 7.5 also 8-bit integers → Int32. From 8.0 also BF16 → FP32 and FP64 → FP64 | this PR, through LLVM's intrinsics | RTX PRO 6000: 196, RTX 4060 Laptop: 278, and CUDA.jl's CI target at v6.6.0 |
| NVIDIA B200 (SM100a/f) | `tcgen05.mma`, per workgroup | FP16 → FP32, output tiles of 64×64, 128×128 and 128×256 | this PR, as PTX text | B200: 289 |
| NVIDIA Hopper (SM90a) | `wgmma.mma_async`, per 128-thread warpgroup | FP16 → FP32, 64×N×16 with N from 8 to 256 in steps of 8 | this PR, as PTX text | H100 NVL, H100 SXM, H200: 300 each |
| Intel Max 1550 (Xe-HPC) | `dpas`, per 16-lane sub-group | FP16 → FP32, 8×16×16 | [oneAPI.jl#815](https://github.com/JuliaGPU/oneAPI.jl/pull/815), merged | Max 1550: 137 |
| AMD Instinct MI200, MI300, MI350 | MFMA, per 64-lane wavefront | FP16 and BF16 → FP32 at 16×16×16, FP32 at 16×16×4 | [AMDGPU.jl#1284](https://github.com/JuliaGPU/AMDGPU.jl/pull/1284), merged | MI210, MI250, MI300X, MI350X: 146 each, and AMDGPU.jl's ROCm CI target |
| AMD RDNA 3 | WMMA, per 32-lane wave | FP16 and BF16 → FP32 at 16×16×16 | AMDGPU.jl | not run |
| Apple GPUs | software | – | [Metal.jl#1233](https://github.com/JuliaGPU/Metal.jl/pull/1233), merged, has the operands for an adapter | not run |
| CPU (PoCL) | software | – | – | 127 |

The public kernel's assembly shows the instruction on every device that ran: `mma.sync` on RTX PRO,
RTX 4060, `wgmma.mma_async` on H100 NVL, H100 SXM and H200, `tcgen05.mma` on B200, `dpas.8x8` on Max 1550 and `v_mfma_` for FP16, BF16 and FP32 on the AMD GPUs.
[Hardware handoff](brief_hardware_agents.md)

- **What the suite covers.** Seeded C, clipped edges, all eight placements of A, B and C in global
  or shared memory, and aligned views inside NaN-filled parents.
- **AMD software path.** The four MI devices passed 123 checks with it, on KernelInterface 0.4.
- **Package suite.** 2,960 CPU back-end checks pass on Julia 1.13.3, and Runic finds nothing
  to format. On `er/tensorcores_intel_ki05` with #990 merged, 2,997 passed on Julia 1.13.4 and the
  docs build passed on Julia 1.13.3.
- **Exact results.** On Max 1550, 1,650 combinations of workgroup, tile, factor and step matched
  the CPU at 512², 1024², 1031², 2048² and 4096². On the RTX 4060, 373 did at 300², 512² and 4096².
  On H100 NVL and H200, 2,594 and 2,589 of the
  2,790 combinations of the full sweep at 512² and 4096² matched, and none gave a wrong result.
  128 on each, 256×256 tiles with 512 or 1,024 work-items, failed in `ptxas` and now use
  `mma.sync`, which matched on an H100 SXM. The rest stopped after 15 minutes of compiling, all
  but one with 64 work-items. On B200, per-element counters confirmed one read
  and one write of C across 16 user-selected panels, and no access for an empty K. PoCL's software
  selection matched the scalar reference on 676 type pairs. On MI210, MI250, MI300X and MI350X, every
  launch of a 1,140-combination sweep at 512² and 4096² compiled within 15 minutes and matched.
- **Register warning.** In the AMD sweeps, the 88 launches that need more than twice a lane's 512
  registers compiled in a median of 10 minutes or more, against 16 to 27 seconds for the others.
  At 4096² the fastest of them took five times as long as the fastest launch. These counts predate
  the unit grid, which holds fewer A and B fragments, so fewer launches warn now.
- **`@late_inline`.** On MI250, the five fastest launches of the AMD GPUs compiled in 3 to 10 s
  instead of 7 to 30 s, and the three slowest in 78 to 340 s instead of 274 to 902 s. They ran
  within 6% at 512² and 1 to 17% faster at 4096². On the CPU, the four launches timed ran 2 to 11%
  faster, and the one with factor 1×1 compiled in 375 s instead of 256 s. With software pieces
  marked too, one CPU launch ran 1.85 times slower. The suite passed 140 checks on MI210 and MI250
  and 128 on the CPU, and AMDGPU.jl's package suite passed. On the RTX PRO and B200 the suites
  passed and the fastest launches ran as before.
- **Offline compilation.** 30 CUDA warp-instruction cases assembled for SM80 and SM120, and six
  PTX cases were verified for SM70 and SM75. AMD emitted all eight expected instructions for
  gfx1100, gfx90a and gfx942 and passed 1,036 fragment-layout checks. The earlier Ada reproducer
  passed all 1,280 cases on RTX PRO with `ptxas` 13.5.37.
- **CI.** GitHub runs the CPU tests and the docs. Buildkite runs the shared suite through the
  backend packages, and a draft PR opts in with `[only tests]`.
  [GitHub CI](.github/workflows/ci.yml) · [Buildkite](.buildkite/pipeline.yml)

## Performance results

Dense `C += A * B` on resident FP16 inputs with FP32 accumulation, computed by the vendor's GEMM,
by previous KA and by this PR's tensor kernel. A rate is `2N³/time`. Previous KA uses scalar FP32
fused multiply-adds, so its share is of the FP32 peak. The other two are compared with the dense
FP16 tensor peak.

<table>
<tr><th rowspan="2">GPU</th><th colspan="2">Peak (TFLOP/s)</th><th rowspan="2">Matrix</th><th colspan="3">Time (µs)</th><th colspan="3">Share of peak (%)</th></tr>
<tr><th>FP32</th><th>FP16 tensor</th><th>Vendor GEMM</th><th>Previous KA</th><th>KA tensor cores</th><th>Vendor GEMM</th><th>Previous KA</th><th>KA tensor cores</th></tr>
<tr><td rowspan="2">RTX PRO 6000 Server</td><td rowspan="2" align="right">120</td><td rowspan="2" align="right">467.8</td><td>512×512</td><td align="right">17.8</td><td align="right">66.7</td><td align="right">30.7</td><td align="right">3.2</td><td align="right">3.4</td><td align="right">1.9</td></tr>
<tr><td>4096×4096</td><td align="right">431.4</td><td align="right">21,640.3</td><td align="right">1,235.4</td><td align="right">68.1</td><td align="right">5.3</td><td align="right">23.8</td></tr>
<tr><td rowspan="2">RTX 4060 Laptop</td><td rowspan="2" align="right">16.0</td><td rowspan="2" align="right">32.1</td><td>512×512</td><td align="right">51.1</td><td align="right">338.5</td><td align="right">55.9</td><td align="right">16.4</td><td align="right">4.9</td><td align="right">15.0</td></tr>
<tr><td>4096×4096</td><td align="right">4,407.5</td><td align="right">155,953.5</td><td align="right">7,186.5</td><td align="right">97.2</td><td align="right">5.5</td><td align="right">59.6</td></tr>
<tr><td rowspan="2">B200</td><td rowspan="2" align="right">75</td><td rowspan="2" align="right">2,250</td><td>512×512</td><td align="right">18.7</td><td align="right">52.9</td><td align="right">24.2</td><td align="right">0.64</td><td align="right">6.8</td><td align="right">0.49</td></tr>
<tr><td>4096×4096</td><td align="right">158.3</td><td align="right">19,643.4</td><td align="right">602.0</td><td align="right">38.6</td><td align="right">9.3</td><td align="right">10.1</td></tr>
<tr><td rowspan="2">Max 1550, one stack</td><td rowspan="2" align="right">26.2</td><td rowspan="2" align="right">419.4</td><td>512×512</td><td align="right">58.7</td><td align="right">148.8</td><td align="right">85.9</td><td align="right">1.1</td><td align="right">6.9</td><td align="right">0.75</td></tr>
<tr><td>4096×4096</td><td align="right">5,384.2</td><td align="right">72,637.1</td><td align="right">2,267.6</td><td align="right">6.1</td><td align="right">7.2</td><td align="right">14.5</td></tr>
<tr><td rowspan="2">MI210</td><td rowspan="2" align="right">22.6</td><td rowspan="2" align="right">181.0</td><td>512×512</td><td align="right">41.5</td><td align="right">91.5</td><td align="right">61.3</td><td align="right">3.6</td><td align="right">13.0</td><td align="right">2.4</td></tr>
<tr><td>4096×4096</td><td align="right">1,212.3</td><td align="right">37,340.0</td><td align="right">1,894.2</td><td align="right">62.6</td><td align="right">16.3</td><td align="right">40.1</td></tr>
<tr><td rowspan="2">MI250, one die</td><td rowspan="2" align="right">22.6</td><td rowspan="2" align="right">181.0</td><td>512×512</td><td align="right">40.1</td><td align="right">94.0</td><td align="right">59.9</td><td align="right">3.7</td><td align="right">12.6</td><td align="right">2.5</td></tr>
<tr><td>4096×4096</td><td align="right">1,192.1</td><td align="right">40,233.5</td><td align="right">1,907.0</td><td align="right">63.7</td><td align="right">15.1</td><td align="right">39.8</td></tr>
<tr><td rowspan="2">MI300X</td><td rowspan="2" align="right">163.4</td><td rowspan="2" align="right">1,307.4</td><td>512×512</td><td align="right">34.2</td><td align="right">36.3</td><td align="right">31.0</td><td align="right">0.60</td><td align="right">4.5</td><td align="right">0.66</td></tr>
<tr><td>4096×4096</td><td align="right">386.7</td><td align="right">10,075.5</td><td align="right">492.3</td><td align="right">27.2</td><td align="right">8.3</td><td align="right">21.4</td></tr>
<tr><td rowspan="2">MI350X</td><td rowspan="2" align="right">144.2</td><td rowspan="2" align="right">2,300</td><td>512×512</td><td align="right">25.7</td><td align="right">34.9</td><td align="right">26.6</td><td align="right">0.45</td><td align="right">5.3</td><td align="right">0.44</td></tr>
<tr><td>4096×4096</td><td align="right">176.9</td><td align="right">9,685.3</td><td align="right">438.3</td><td align="right">33.8</td><td align="right">9.8</td><td align="right">13.6</td></tr>
<tr><td rowspan="2">H100 NVL</td><td rowspan="2" align="right">60</td><td rowspan="2" align="right">835.5</td><td>512×512</td><td align="right">24.6</td><td align="right">64.3</td><td align="right">26.2</td><td align="right">1.3</td><td align="right">7.0</td><td align="right">1.2</td></tr>
<tr><td>4096×4096</td><td align="right">308.5</td><td align="right">24,246.6</td><td align="right">1,060.6</td><td align="right">53.3</td><td align="right">9.4</td><td align="right">15.5</td></tr>
<tr><td rowspan="2">H200</td><td rowspan="2" align="right">67</td><td rowspan="2" align="right">989.5</td><td>512×512</td><td align="right">24.5</td><td align="right">57.3</td><td align="right">27.6</td><td align="right">1.1</td><td align="right">7.0</td><td align="right">0.98</td></tr>
<tr><td>4096×4096</td><td align="right">228.1</td><td align="right">21,331.1</td><td align="right">920.6</td><td align="right">60.9</td><td align="right">9.6</td><td align="right">15.1</td></tr>
</table>

- **Above the FP32 peak.** At 4096² the tensor kernel reaches 228 TFLOP/s on B200,
  60.61 TFLOP/s on Max 1550 and 19.1 TFLOP/s on the RTX 4060 Laptop, where the FP32 peaks are 75,
  26.2 and 16.0 TFLOP/s. The AMD GPUs reach 1.7 to 3.2 times their FP32 peak.
- **rocBLAS is faster.** With the same FP16 inputs, rocBLAS takes about two thirds of the tensor
  kernel's time at 4096² on MI210 and MI250, four fifths on MI300X and two fifths on MI350X. At 512²
  it is 1.5 times as fast on MI210 and MI250, and within 10% on MI300X and MI350X.
  [More AMD instructions](#future-extensions)
- **FP32 vendor GEMMs.** The vendor column is an FP32 GEMM on Max 1550 only. oneMKL reaches 97%
  of its FP32 peak at 4096². rocBLAS in FP32 selects FP32 MFMA kernels and takes 3,561.9 µs on
  MI210, 3,647.6 µs on MI250, 1,244.9 µs on MI300X and 1,185.2 µs on MI350X at 4096², 1.9 to
  2.7 times the tensor kernel's time.
- **KernelInterface 0.5 at 512².** With #990, constructing a kernel whose workgroup size is a
  run-time value takes 8.4 µs instead of 0.9 µs, and the example constructs its kernel on every
  call. Every row here is on 0.4.
### Method

- **Timing.** Fastest of 17 launches after five warmups, timed through GPU synchronization. Each
  run restores the same seeded C outside the timer. The full output of each path is checked
  exactly against a CPU reference. An idle RTX 4060 Laptop drops to 210 MHz, so there a
  compute-only kernel of 3 ms runs before each timed launch, and each path has its own process.
- **Kernels.** The tensor kernel is `optimized_matmul!`, which keeps C in the workgroup and loads
  `step` columns of A and rows of B at a time. Previous KA is its 16×16 shared-memory kernel with the final store changed
  to `+=`. On NVIDIA the vendor GEMM is cuBLAS's tensor-core `cublasGemmEx` (FP16 inputs, FP32
  accumulation, α=β=1), the same precision as KA. On AMD it is rocBLAS's `gemm_ex!` with FP16 A and B,
  an FP32 C and α=β=1. On MI210 and MI250 it selects FP16 MFMA kernels, and on MI300X and MI350X rocBLAS
  passes it to hipBLASLt. oneMKL has no FP16 GEMM, so on Intel it multiplies the same values in FP32.
  [Tensor kernel](examples/tensor_matmul_optimized.jl) · [Previous KA kernel](examples/performant_matmul.jl) · [Benchmark](examples/tensor_matmul_benchmark.jl)
- **Devices.** One Level Zero device is one of the Max 1550's two stacks. One MI250 device is one
  of the card's two dies.
- **Reproduce.** On NVIDIA, `julia --project=<env> examples/tensor_matmul_benchmark.jl dense n workgroupsize tile factor step`,
  with a row of the launch table, e.g. `dense 4096 16,16 128,256 4,8 16`.
  That mode calls cuBLAS, so on Intel and AMD the same procedure ran with `oneArray` and
  `ROCArray` inputs.

**Launch parameters.** They are keywords of the example, as in
`optimized_matmul!(backend, C, A, B; step = 32, workgroupsize = (16, 16), tile = (128, 128), factor = (4, 2))`,
and all four are required.
A factor counts native fragments: 16×8 outputs on NVIDIA, 8×32 on Max 1550 and 16×16 on AMD.

| GPU | Matrix | `workgroupsize` | `tile` | `factor` |
| --- | --- | --- | --- | --- |
| RTX PRO 6000 Server, B200 | 512² | `(16, 16)` | `(64, 64)` | `(2, 2)` |
| RTX PRO 6000 Server, B200 | 4096² | `(16, 16)` | `(128, 256)` | `(4, 8)` |
| RTX 4060 Laptop | 512² | `(8, 8)` | `(64, 64)` | `(4, 4)` |
| RTX 4060 Laptop | 4096² | `(8, 8)` | `(128, 64)` | `(4, 2)` |
| Max 1550 | 512² | `(32, 16)` | `(64, 64)` | `(1, 1)` |
| Max 1550 | 4096² | `(16, 16)` | `(128, 256)` | `(4, 4)` |
| H100 NVL | 512² | `(16, 16)` | `(64, 32)` | `(4, 4)` |
| H200 | 512² | `(16, 16)` | `(64, 32)` | `(1, 1)` |
| H100 NVL | 4096² | `(16, 16)` | `(128, 256)` | `(8, 2)` |
| H200 | 4096² | `(16, 16)` | `(128, 256)` | `(4, 8)` |
| MI210 | 512² | `(8, 8)` | `(32, 32)` | `(1, 1)` |
| MI250 | 512² | `(8, 8)` | `(32, 32)` | `(2, 1)` |
| MI300X, MI350X | 512² | `(16, 16)` | `(32, 32)` | `(2, 1)` |
| MI210, MI250 | 4096² | `(16, 16)` | `(128, 256)` | `(8, 1)` |
| MI300X | 4096² | `(8, 8)` | `(128, 128)` | `(2, 2)` |
| MI350X | 4096² | `(8, 8)` | `(128, 128)` | `(4, 2)` |

The first two rows ran with `step` 128 for 64×64 and 64 for 128×256 on the native paths of B200
and Hopper, and 32 below 2048² and 16 from 2048² on register instructions. H100 NVL and H200 used `step = 128`
at 512² and 64 at 4096², RTX 4060 32 at 512² and 16 at 4096², and
Max 1550 32 at both. The AMD GPUs used 64 at 512², and at 4096² MI300X used 64 and the others 32. `wgmma`
ignores the factor.

**Software.**

| GPU | Software | KernelInterface | KA revision |
| --- | --- | --- | --- |
| RTX PRO 6000 Server | Julia 1.13.3, CUDACore 6.6.0, driver 620.70.06, `ptxas` 13.5.79, cuBLAS 13.11.0, `sm_120a` | 0.4 | `er/tensorcores`, 2026-12-19, faster of two runs |
| RTX 4060 Laptop | Julia 1.13.3, CUDACore 6.6.0, driver 616.56 on Windows 11, `ptxas` 13.5.79, cuBLAS 13.11.0, `sm_89` | 0.4 | `b67bb3d`, 2026-12-23, faster of two runs, tensor kernel the fastest launch of the sweep |
| B200 | Julia 1.13.3, CUDACore 6.6.0, driver 620.70.06, `ptxas` 13.5.79, cuBLAS 13.11.0, `sm_100a` | 0.4 | `er/tensorcores`, 2026-12-19, faster of two runs |
| H100 NVL | Julia 1.13.4, CUDACore 6.6.0 (CUDA.jl `main` at `bce7f65`), driver 620.70.10, `ptxas` 13.5.79, cuBLAS 13.11.0, `sm_90a` | 0.4 | `b67bb3d`, 2026-12-24, vendor and previous KA the faster of two runs, tensor kernel the fastest launch of the sweep |
| H200 | Julia 1.13.4, CUDACore 6.6.0 (CUDA.jl `main` at `bce7f65`), driver 620.70.10, `ptxas` 13.5.79, cuBLAS 13.11.0, `sm_90a` | 0.4 | `b67bb3d`, 2026-12-26, each kernel timed alone: vendor and previous KA the faster of two runs, tensor kernel the fastest of the sweep's five fastest launches |
| Max 1550, one stack | Julia 1.13.3, oneAPI.jl `main` at `7638c9a` with the [edit and the register-file option](#dependencies), oneMKL 2026.2.0, Intel compute runtime 25.18.33578 | 0.4 | `er/tensorcores`, vendor and previous KA 2026-12-20, faster of two runs, tensor kernel 2026-12-23, the fastest launch of the sweep; suite and examples 2026-12-25 on `b67bb3d` with both oneAPI.jl PRs, see [Dependencies](#dependencies) |
| MI210, MI250, MI300X, MI350X | Julia 1.13.4, AMDGPU.jl `main` at `96c2802`, ROCm 10.2.1, rocBLAS 5.8.0 | 0.4 | vendor and previous KA `0352e30`, 2026-12-24, the faster of two runs; tensor kernel `96bde4a`, 2026-12-26, the fastest launch of the sweep |

[Dependencies](#dependencies)

### Peak rates

Sources: [NVIDIA dense tensor peaks](https://docs.cloud.google.com/compute/docs/gpus#blackwell-architecture) ·
[RTX PRO Server](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/) ·
[RTX 4060 Laptop](https://www.nvidia.com/en-us/geforce/laptops/compare/) ·
[Ada tensor rates](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf) ·
[HGX B200](https://www.nvidia.com/en-us/data-center/hgx/) ·
[H100](https://www.nvidia.com/en-us/data-center/h100.html) ·
[H200](https://www.nvidia.com/en-us/data-center/h200/) ·
[Intel Xe-core rates](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2024-2/intel-xe-gpu-architecture.html) ·
[Max 1550](https://www.intel.com/content/www/us/en/products/sku/232873/intel-data-center-gpu-max-1550/specifications.html) ·
[MI210](https://www.amd.com/content/dam/amd/en/documents/instinct-business-docs/product-briefs/instinct-mi210-brochure.pdf) ·
[MI250](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instinct-mi200-datasheet.pdf) ·
[MI300X](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf) ·
[MI350X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html)

Derived: H100 NVL and H200 are half of NVIDIA's 1,671 and 1,979 TFLOP/s, which assume sparsity. Max 1550 is Intel's rate
per Xe-core times 64 Xe-cores and 1.6 GHz. One MI250 die is half the card. The RTX 4060 Laptop is
3,072 cores times two operations at 2.61 GHz, the clock it held in the timed runs; NVIDIA lists up to
2.37 GHz. Its tensor peak is for FP32 accumulation, which on Ada is twice the FP32 rate.

## Open issues

- **Long Julia compile times in some cases.** A unit holds A, B and C for each of its pieces, and
  Julia generates their reads and writes once per piece. With a small factor or a large tile, Julia's
  type inference and IR generation take minutes: a 512² launch on MI210 with factor 1×1 took 435 s
  and 7.1 GB. Three pragmatic fixes ease this without removing the per-piece copies:
  - **Register warning.** It flags the launches that compile for minutes, none of which is among
    the fastest.
  - **`@late_inline`.** Julia compiles the per-piece reads and writes once, and LLVM inlines them:
    compiles were 2 to 4 times faster on MI250. Its [hook](src/gpucompiler_ext.jl) belongs in
    GPUCompiler. The AMD GPUs, the CPU, the RTX PRO and the B200 have run it.
  - **Closures compiled once.** `Base.@constprop :none` on the closures over a unit's blocks and
    over the rows of a block's instruction tiles: Julia infers each body once. With `@late_inline`,
    the tuned 128×64 launch on the RTX PRO compiled in 1.7 s instead of 2.8 s.

  [Results](#hardware-and-testing)

## Open items

- **RTX 4060 sweep.** It covers 373 of the 1,284 combinations per size, because long steps on
  small workgroups take minutes to compile: every workgroup, tile and factor at step 16 whose C
  fits the registers, then step 32 for the 30 fastest shapes and step 64 for the 10 fastest.
- **RTX PRO 6000.** Needs a rerun of the suite: it passed 196 checks before the last view checks
  were added.
- **This tree.** The Max 1550, the RTX 4060, the four AMD GPUs and the Hopper GPUs have run the branch rebased
  onto `main` and without #990. The RTX PRO and B200 results are from before the rebase. The
  docs build has not run on it either.
- **Re-runs.** Of the NVIDIA GPUs, the RTX 4060, H100 NVL and H200 have run the reads without
  bounds checks and the Max 1550's changes to them and to the example's K loop. The unit grid and the example's
  load-then-multiply steps have run only on the RTX PRO and B200. The NVIDIA, AMD and Max 1550
  GPUs will re-run the suite, and their timings with a full parameter sweep.
- **KernelInterface 0.5.** NVIDIA has run only on 0.4.
- **Max 1550 CI target.** It fails oneAPI.jl's own check that another sub-group width throws,
  which the oneAPI.jl edit removes, and KA's private "in-place" test, which oneAPI.jl skips only
  on the LTS driver while the system IGC is 2.11. Neither involves the MXU code.
- **Rare wrong result on the Max 1550.** About 1 in 60,000 launches of the 128-register kernel loses
  one `dpas` result from an accumulator: 6 times, all on c552 nodes (5 on c552-001 in 296,000
  launches), always one row of 8 lanes late in the K loop, with and without IGC's LdStCombine pass.
  None in 64,000 launches on c551-009, which at this rate is not a significant difference. A kernel
  with the same footprint written with oneAPI.jl alone never failed in 792,000 launches. Set aside
  for now.
- **RDNA 3.** Compiled for gfx1100, never run.
- **Terms.** A terminology pass is pending: code, docs and messages use several words for the
  same MXU concepts, and will use one term each before merge.
- **`MXUColumn`.** Its two forms overlap: `MXUColumn(col)` (Intel) and `MXUColumn(position)`
  (NVIDIA's B) differ only in what one vector load covers, where the column offset is added and how
  a misaligned region is read. A prototype with one form, where a rule gives what one load covers,
  is 10 lines shorter but changes the NVIDIA and Intel code. Find one abstraction for both, and time
  it on both.
- **Quality assurance.** `@late_inline` redefines `GPUCompiler.optimize!` for the GPU targets, which
  Aqua reports as type piracy. The test treats that method as KA's own until GPUCompiler has a hook.
- **Abstractions for selecting `wgmma`.** KA picks the narrowest `wgmma` from each instruction's
  shape, width and C layout, and CUDA gives each thread's registers. CUDA still states the 255
  registers a thread can address, the 32 more that `ptxas` needed besides the accumulators on the
  H100 and the panel depth of 128, and SM100 lists its validated tiles. Look into abstractions for
  this part. [Selection](ext/CUDACoreExt.jl) · [Core](src/mxu.jl)
- **Upstream.** #990 is open, the oneAPI.jl and AMDGPU.jl PRs are merged but not released, and oneAPI.jl's
  `main` needs KernelInterface 0.5.
  [Dependencies](#dependencies)

## Dependencies

The branch is on KernelInterface 0.4 and does not load with the released backend packages. It stays
on 0.4 and moves to 0.5 by a rebase once #990 merges. It needs:

| Needs | State | Revision used |
| --- | --- | --- |
| `dpas`: [oneAPI.jl#815](https://github.com/JuliaGPU/oneAPI.jl/pull/815) | merged, not released | `main` at `7638c9a` |
| MFMA: [AMDGPU.jl#1284](https://github.com/JuliaGPU/AMDGPU.jl/pull/1284) | merged, not released | `main` at `96c2802` |
| 16-lane kernels on Max 1550: an edit of oneAPI.jl, or KernelInterface 0.5 | declined upstream, or open | both ran, see below |
| 256 registers per thread on Max 1550: a `register_file` option in oneAPI.jl | [oneAPI.jl#847](https://github.com/JuliaGPU/oneAPI.jl/pull/847), approved, not merged | suite: `4b1ee71` with the edit and `0e13bb2` cherry-picked; timings: the edit plus the option on `7638c9a` |
| The 8-row shape from oneAPI.jl's shape query, which also reports 1, 2 and 4 rows and more types with [oneAPI.jl#848](https://github.com/JuliaGPU/oneAPI.jl/pull/848) | approved, not merged | `4b1ee71` with the edit and `f7e8fa1` cherry-picked |

- **Max 1550 with both PRs.** The branch passes `register_file = :large`, so it requires #847, and
  it takes only the 8-row shape, which #848's query reports among others. Both PRs are on oneAPI.jl
  `main`, which needs KernelInterface 0.5, so for 0.4 they are cherry-picked onto `4b1ee71`, the
  last 0.4 commit, after the edit below. On 2026-12-25, with KA at `b67bb3d` and this change, before
  the unit grid, the query returned the 8-, 4-, 2- and 1-row shapes and `mxu_shapes` kept `((8, 32, 16),)`; oneAPI.jl's matrix tests passed 267 of 267, the
  suite 137 of 137, and the three examples ran. The timings are from `7638c9a` with the edit and
  the option.
- **Why Intel needs more.** `dpas` needs a kernel compiled for 16 lanes, which line 44 of the
  [Intel source](ext/oneAPIExt.jl) requests. On KernelInterface 0.4, oneAPI.jl compiles every
  KernelInterface kernel for 32 lanes on Max 1550 and throws an `ArgumentError` for another width.
  Either change below lifts that.
- **Edit oneAPI.jl.** `src/oneAPIKernels.jl`, lines 119–122 at `7638c9a`, forward the requested width:

  ```julia
  sub_group_size = KI.sub_group_size(backend)                          # lines 119–122
  if get(kwargs, :sub_group_size, sub_group_size) != sub_group_size
      throw(ArgumentError("KernelInterface kernels are compiled for a sub-group size of ..."))
  end
  sub_group_size = get(kwargs, :sub_group_size, KI.sub_group_size(backend))   # become
  ```

  oneAPI.jl declined this for KernelInterface 0.4, which promises that a kernel's width equals
  `KI.sub_group_size(backend)`. The Max 1550 results here use the edit on `7638c9a`.
- **Or integrate KernelInterface 0.5:
  [KernelAbstractions.jl#990](https://github.com/JuliaGPU/KernelAbstractions.jl/pull/990)**, open at
  `8a32765`. A kernel then requests a width in `KI.sub_group_sizes(backend)`, and oneAPI.jl needs no
  edit for 16 lanes. Merge the PR into this branch and change three places:

  ```julia
  # src/backend_launch.jl: the PR's helper also takes the launch, at its definition and three calls
  with_kernel_options(compile, kernel, args...)            # in the PR, calls compiler_options(kernel)
  with_kernel_options(compile, kernel, launch, args...)    # becomes, calls compiler_options(kernel, launch)

  # src/mxu_workgroup.jl, line 74, and the same expression in the suite and the benchmark
  width = KI.supports_subgroups(backend) ? KI.sub_group_size(backend) : 32
  width = first((KI.sub_group_sizes(backend)..., 32))      # becomes

  # ext/oneAPIExt.jl, line 23: the 32-lane unit stays
  map(s -> (s[1], KI.sub_group_size(b), s[3]), shapes())
  map(s -> (s[1], first(KI.sub_group_sizes(b)), s[3]), shapes())   # becomes
  ```

  The fork's branch `er/tensorcores_intel_ki05` has this integration on an earlier revision, which
  the Max 1550 and the four AMD GPUs ran on 2026-12-18. Every backend then needs its `tb/ki-0.5`
  branch (CUDA.jl at `b4c8e14`), and so do GPUArrays.jl and AcceleratedKernels.jl. oneAPI.jl's
  `main` is on KernelInterface 0.5 since `ea6c6e5` (#839). AMDGPU.jl's branch lacks #1284, so AMD
  needs `main` merged with `tb/ki-0.5` (`187724b`), which merges without conflict.
- **Same performance.** On Max 1550, on 2026-12-18, both routes generated the same code and
  matched from 2048², within 0.3% at 4096². At 512² the edit was about 10 µs faster.
  [KernelInterface 0.5 at 512²](#performance-results)
- **Releases.** `oneAPI = "2"` and `AMDGPU = "2"` in `Project.toml` need the first releases that
  have these PRs; oneAPI.jl's will be on KernelInterface 0.5.
- **Buildkite.** `.buildkite/pipeline.yml` develops both backends from `main`, which has the two PRs.
  oneAPI.jl's `main` and, at `0e356fc`, CUDA.jl's need KernelInterface 0.5, so their jobs cannot
  resolve on this branch.

## Impact on precompilation, library size and existing kernels

| Metric | `main` | This branch | Change (%) |
| --- | ---: | ---: | ---: |
| Package precompilation | 23.52 s | 24.08 s | +2.37% |
| Package import | 3.62 s | 3.70 s | +2.10% |
| First ordinary kernel launch | 0.680 s | 0.679 s | −0.19% |
| Library source lines | 10,805 | 12,055 | +11.57% |
| Library source size | 408.8 KiB | 470.2 KiB | +15.02% |
| Whole package tree, uncompressed | 0.919 MiB (940.6 KiB) | 1.128 MiB (1,154.8 KiB) | +22.77% |
| KA precompile cache on CPU (`.ji` + `.so`) | 20.44 MiB | 21.48 MiB | +5.06% |

- **Base.** Every row compares `er/tensorcores` at `05bf345` with `main` at `1a27f98`.
- **Source.** Of 1,250 net new lines, 829 are in core and 421 in backend extensions: 330 CUDA,
  57 AMD and 34 Intel. Counts include comments and blank lines in `src/`, `ext/` and
  `lib/KernelInterface/src/`. The whole tree adds tests, examples and docs.
- **Timings.** Fastest of three fresh processes, interleaved, on one core of a Skylake node with
  Julia 1.13.3, on 2026-12-20. Import and first launch differ by less than their spread between runs.
- **Existing kernels.** Five ordinary PoCL kernels and their host launch path produced identical
  optimized LLVM. That comparison predates the Intel extension and the whole-block reads.

[Latency measurements](perf/latency)

## Shortcomings

- **B200 staging.** A workgroup has one pair of shared A/B panels and waits for each panel's
  multiplies before it refills them: 128 waits at K = 4096 for a 128×256 tile. Double buffering
  could overlap the preparation of the next panel. Strided or clipped operands can need scalar
  copies. [B200 source](ext/CUDACoreExt.jl)
- **Error recovery.** A lane that traps while its warp owns B200 tensor memory can prevent the
  release, and CUDA needs a process restart after a fatal error such as an illegal address. A
  failure flag reduced over the workgroup avoids this: on B200 it was raised on the host and the
  launch retried in the same context.
  [Workgroup error handling](docs/src/kernels.md#workgroup-participation) · [CUDA error reporting](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TYPES.html)
- **Padding.** On CUDA a launch of 48 work-items runs on 64 lanes and keeps the 48 logical
  indices. A kernel that also uses a group reduction or scan rejects it: supply a multiple of 32.
- **Max 1550 operand reads.** Vector loads need dense FP16 operands with 4-byte aligned columns
  and K panels in multiples of 16. An odd row count, a strided view or a clipped edge tile uses
  checked scalar reads: 1031² takes 4.5× as long as 1024² with the same launch, and at 128
  registers 4100² 2.5× as long as 4096². C is seeded and stored element by element. [Intel source](ext/oneAPIExt.jl)
- **Name clash.** A local function named like an imported `mxu_muladd!` can trigger the
  missing-workspace error. Give it another name.

## Future extensions

- **KernelInterface 0.5.** Rebase the branch onto KernelInterface 0.5 once
  [#990](https://github.com/JuliaGPU/KernelAbstractions.jl/pull/990) merges. The port has run on
  `er/tensorcores_intel_ki05`. [Dependencies](#dependencies)
- **Unaligned shared panels.** `tcgen05` and `wgmma` copy A and B into shared memory 16 bytes at
  a time, which needs 16-byte aligned columns. Otherwise each element is copied alone: at 1031²
  `wgmma` takes 213.4 µs on the H200 and `mma.sync` 108.0 µs. Aligned reads shifted into place
  would avoid this. [Panel loader](ext/CUDACoreExt.jl)
- **NVIDIA fragment loads and stores.** `ldmatrix`, `stmatrix` and `movmatrix` load, store and
  transpose an `mma.sync` fragment for a whole warp. LLVM has the intrinsics. Neither CUDA.jl
  nor this PR uses them. On the register path, each A register holds two values a column apart,
  so column-major A is read 16 bits at a time from global memory. Staging A in shared memory
  and reading it with one `ldmatrix` per fragment would replace those reads. The API allows
  this: `mxu_synchronize` covers areas in shared memory.
- **Sparse multiplies.** NVIDIA's `mma.sp` and the sparse forms of `wgmma` and `tcgen05.mma`
  take A without its zeros, which are half of every row, and the positions of the kept values
  as extra inputs. AMD's `smfmac` is sparse as well. No backend package wraps them.
- **Block-scaled multiplies.** NVIDIA's block-scale forms of `mma.sync` and `tcgen05.mma` and
  Intel's `bdpas` take values that share one multiplier per block, and the multipliers of A and
  B as extra arguments. No backend package wraps them.
- **More AMD instructions.** The adapter calls three MFMA instructions, and better performance
  needs more: MI350X has 16×16×32 for FP16 and BF16, twice the K per instruction, and rocBLAS's
  kernel for 4096² on MI210 uses 32×32×8. A fork branch
  of AMDGPU.jl wraps 19 dense MFMA instructions, each run on hardware. Neither AMDGPU.jl nor
  this PR has them yet.
  [Fork branch](https://github.com/evelyne-ringoot/AMDGPU.jl/tree/er/mfma-cdna-extensions) · [AMDGPU.jl#1313](https://github.com/JuliaGPU/AMDGPU.jl/pull/1313)
- **Intel XMX.** The adapter calls FP16 → FP32 `dpas` at 8 rows. [oneAPI.jl#848](https://github.com/JuliaGPU/oneAPI.jl/pull/848) (approved)
  wraps FP16 and BF16 into FP32 or the input type and same-sign 8-bit integers into Int32, at 1, 2, 4
  or 8 rows, and its shape query reports them. This PR doesn't register them yet. TF32 and mixed-sign
  8-bit, dropped from #848, need a stepping check and a query with two input types. 8-lane Arc devices, unaligned vector loads, vector C
  transfers and OpenCL remain.
  [Operand layout](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroup_matrix_multiply_accumulate.html) · [SPIR-V instruction](https://github.khronos.org/SPIRV-Registry/extensions/INTEL/SPV_INTEL_subgroup_matrix_multiply_accumulate.html)
- **Metal.** Software today. Metal.jl has merged the operands an adapter needs.
  [Integration with Metal](#integration-with-metal)
- **CPU.** Software today. AMX and SME need a native PoCL path.
  [Integration with PoCL](#integration-with-the-current-pocl-cpu-backend)
- **OpenCL.** `cl_khr_cooperative_matrix` needs a verified Julia and driver path.
  [Khronos](https://www.khronos.org/blog/opencl-cooperative-matrix-extensions-are-here)

### Integration with the current PoCL CPU backend

`CPU()` already runs the same `@mxumem`/`mxu_muladd!` kernel in software. Native PoCL fits the
existing storage, load, multiply and release hooks. The group stages and publishes collectively while a
CPU worker owns AMX tiles or SME ZA. PoCL needs per-CPU shape/type queries, Julia/LLVM emission
its translator accepts (e.g. cooperative SPIR-V), and convergent per-tile lowering with AMX tile
configuration/OS permission or SME streaming mode/vector length. Verify seeded/clipped results and
native instructions on hardware. XMX uses a separate GPU driver.

### Integration with Metal

`MetalExt` only sets `fold_threshold`, so Metal runs MXU kernels in software. The backend side is
merged: [Metal.jl#1233](https://github.com/JuliaGPU/Metal.jl/pull/1233) lets Metal 4's `matmul2d`
take device and threadgroup matrices, `@Const` arguments and their unit-range views as A and B.
That covers FP16 inputs with FP32 accumulation and clipped tiles. Tensor operations need
macOS 26, and the PR was tested on M1 and M3 Pro.

A KA adapter is still to be written. `matmul2d` can run on several SIMD groups at once, as in
Apple's example with four, so it fits the whole-workgroup hooks that B200 uses:

- `mxu_instruction` selects a `matmul2d` operation for the precision, tile and workgroup size,
  where the device and the installed Metal.jl have it.
- `mxu_storage` and `mxu_release` reserve threadgroup panels for A and B at `@mxumem`.
  `mxu_load!` copies the caller's region into them, so data moves only there, although
  `matmul2d` could read device matrices directly.
- `mxu_initial` creates C's cooperative tensor at `@mxumem`, before any A or B is loaded.
  `MtlCooperativeTensor{T}(op, A, B)` takes A and B, and the reserved panels can stand in for
  them if it needs only their types and shapes. Metal.jl owns the tensor's registers and lane
  mapping, so `mxu_load_c` and `mxu_store!` move C between it and the caller's view.
- `mxu_muladd` runs `matmul2d` on the two panels into C.
- Every SIMD group of the operation takes the same path. The shared suite runs with
  `MetalBackend`, including a padded request such as 33 work-items. None of this has run on
  Apple hardware.

Before macOS 26, the 8×8×8 Float32 multiply-accumulate on SIMD-group matrices of Apple7 (M1) and
later is the alternative, as a register instruction whose lane layout Metal.jl hides. Its adapter
defines `mxu_load_a`, `mxu_load_b`, `mxu_load_c` and `mxu_store!` with `simdgroup_load` and
`simdgroup_store`, called by all 32 lanes, and `mxu_muladd` with Metal.jl's `muladd` of three
Float32 fragments. An area holds the fragments, so they must be `isbits`.
[Metal.jl tensor operations](https://github.com/JuliaGPU/Metal.jl/blob/main/docs/src/usage/kernel_advanced.md) · [Metal.jl matrices](https://metal.juliagpu.org/stable/api/kernel/#SIMD-group-matrices) · [Apple feature tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf) · [Metal 4 example](https://developer.apple.com/documentation/metal/running-inline-ml-operations-in-a-shader-with-metal-4)

## Instruction coverage of the backend packages

Matrix instructions that exist, what each Julia package wraps and what this PR registers. The NVIDIA rows, and
the Intel forms not in oneAPI.jl#848, were read from vendor documentation, LLVM and the package sources, last checked on
2026-12-18, and were not run.
[Every instruction still to wrap, with sources](brief_backend_instructions.md)

| Vendor | Instructions | Hardware | Julia package | This PR |
|---|---|---|---|---|
| NVIDIA | `wmma` FP16, BF16 and 8-bit integers at 16×16×16, 32×8×16, 8×32×16 | sm_70, BF16 sm_80 | CUDA.jl `WMMA` | not used |
| NVIDIA | `wmma` TF32 16×16×8 and FP64 8×8×4 | sm_80 | CUDA.jl `main`, not v6.6.0 | not used |
| NVIDIA | `wmma` 4-bit 8×8×32, 1-bit 8×8×128, saturating 8-bit | sm_72 to sm_80 | missing | not used |
| NVIDIA | `mma.sync` FP16, BF16, FP64 8×8×4 and same-sign 8-bit integers, 8×8×4 to 16×8×32 | sm_70 to sm_80 | missing | registered, through the LLVM intrinsics |
| NVIDIA | `mma.sync` TF32, FP64 16×8×K, mixed-sign and saturating 8-bit, 4-bit, 1-bit, FP8, FP6/FP4, block scaling, sparse | sm_75 to sm_120 | missing | not registered |
| NVIDIA | `wgmma.mma_async` FP16 → FP32, A and B from shared memory | sm_90a | missing, and LLVM has no intrinsic | registered, as inline PTX |
| NVIDIA | `wgmma.mma_async` FP16 → FP16, BF16, TF32, FP8, 8-bit, A from registers, sparse | sm_90a | missing, and LLVM has no intrinsic | not registered |
| NVIDIA | `tcgen05.mma` FP16 → FP32 | Blackwell data center | missing | registered, as inline PTX |
| NVIDIA | `tcgen05.mma` BF16, TF32, FP8/FP6/FP4, 8-bit, block scaling, sparse | Blackwell data center | missing | not registered |
| Intel | `dpas` FP16 → FP32 at 8×16×16 | Xe-HPC | oneAPI.jl#815 | registered |
| Intel | `dpas` FP16 → FP32 at 1, 2 or 4 rows, FP16 → FP16 | Xe-HPC and later | missing; wrapped for Xe-HPC in [oneAPI.jl#848](https://github.com/JuliaGPU/oneAPI.jl/pull/848), approved | not registered, [future work](#future-extensions) |
| Intel | `dpas` BF16, 8-bit and 4-bit integers, TF32 | Xe-HPG without TF32, Xe-HPC and later | missing; BF16 and same-sign 8-bit wrapped for Xe-HPC in [oneAPI.jl#848](https://github.com/JuliaGPU/oneAPI.jl/pull/848), approved | not registered, [future work](#future-extensions) |
| Intel | every `dpas` form on Arc A-series (8 lanes) and on Xe2, Xe3 (16 lanes) | Xe-HPG, Xe2, Xe3 | missing: the shape query admits Xe-HPC only | not registered |
| Intel | `dpas` FP8 and FP4, block-scaled `bdpas` | Xe3P | missing: device NA, datatype NA | not registered |
| Intel | `dpasw` | Xe-HPG | missing: device NA, SPIR-V missing | not registered |
| Intel | `dpas` 2-bit integers and mixed integer widths | Xe-HPG, Xe-HPC, Xe2, Xe3 | missing: datatype NA, SPIR-V missing for 2-bit | not registered |
| AMD | MFMA FP16 and BF16 at 16×16×16, FP32 at 16×16×4 | gfx90a, gfx942, gfx950 | AMDGPU.jl#1284 | registered |
| AMD | 16 further dense MFMA: 32×32 tiles, K = 32 on gfx950, 8-bit integers, FP64, XF32 | gfx90a, gfx942, gfx950 | missing; wrapped on [a fork branch](https://github.com/evelyne-ringoot/AMDGPU.jl/tree/er/mfma-cdna-extensions), each run on MI210, MI250, MI300X or MI350X | not registered, [future work](#future-extensions) |
| AMD | MFMA multi-block forms | gfx90a, gfx942, gfx950 | missing: left out of AMDGPU.jl#1313 | not registered |
| AMD | MFMA FP8, scaled FP8/FP6/FP4, sparse `smfmac` | gfx942, gfx950 | missing | not registered |
| AMD | every MFMA on MI100 | gfx908 | excluded: none was available to run them | software path |
| AMD | WMMA FP16 and BF16 → FP32 at 16×16×16 | RDNA 3, RDNA 4 | AMDGPU.jl | RDNA 3 registered, not run |
| AMD | WMMA FP16 → FP16, BF16 → BF16, integers, FP8, sparse | RDNA 3, RDNA 4 | missing | not registered |

[PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) ·
[LLVM NVVM intrinsics](https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/IR/IntrinsicsNVVM.td) ·
[CUDA.jl `wmma.jl`](https://github.com/JuliaGPU/CUDA.jl/blob/master/CUDACore/src/device/intrinsics/wmma.jl) ·
[SPIR-V extension](https://github.khronos.org/SPIRV-Registry/extensions/INTEL/SPV_INTEL_subgroup_matrix_multiply_accumulate.html) ·
[IGC `dpas` lowering](https://github.com/intel/intel-graphics-compiler/blob/master/IGC/Compiler/Optimizer/OpenCLPasses/SpvSubgroupMMAResolution/SpvSubgroupMMAResolution.cpp) ·
[AMD instruction calculator](https://github.com/ROCm/amd_matrix_instruction_calculator) ·
[AMDGPU.jl#1313](https://github.com/JuliaGPU/AMDGPU.jl/pull/1313)
