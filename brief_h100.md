# H100 validation and throughput

Validate the workgroup MXU kernels on an NVIDIA H100 and measure dense FP16 × FP16 → FP32
GEMM against cuBLAS. On `sm_90a` the CUDA extension selects `wgmma` for eligible
whole-workgroup launches and otherwise the 16×8×16 `mma.sync` warp fragment. The H100 NVL and SXM
ran `mma.sync` at `05bf345`; only an H200 has run `wgmma`.
[CUDA source](ext/CUDACoreExt.jl) · [Tensor kernel](examples/tensor_matmul_optimized.jl) · [MXU abstraction guidelines](MXU.md#reviewing-mxu-abstractions)

1. **Environment.** Use the revision containing the MXU implementation. Schedule builds and
   GPU runs on the destination cluster, one Julia process at a time. Follow the CUDA CI
   recipe for this checkout and `lib/KernelInterface`, and add cuBLAS. Precompile CUDA on a
   node with the NVIDIA driver, because CUDA.jl selects its toolkit at that moment. Record
   `CUDA.versioninfo()`, the GPU name and the compilation target.
   [CI setup](.buildkite/pipeline.yml#L15) · [Dependencies](draft_pr.md#dependencies)
2. **Correctness.** Run the shared suite below from the checkout root. On an H100 it
   requires `mma.sync` and no `tcgen05` in the PTX of every register path.
3. **Throughput.** Run the dense benchmark. It checks every launch against a seeded CPU
   reference and times cuBLAS, previous KA and the tensor kernel with the example's defaults
   at five sizes. Capture `mma.sync` from the optimized kernel at each size.
4. **Whole-block reads.** Only Intel's column layout uses them. NVIDIA keeps one bounds-checked
   K loop, so the warp path compiles as it did at `76a1113`. [K loop](src/mxu_workgroup.jl)
5. **Reach 10% of peak.** The dense FP16 tensor peak is 989.5 TFLOP/s, so 4096² has to
   finish in 1,389 µs. If the defaults miss it, time `optimized_matmul!` over its
   `workgroupsize`, `tile` and `factor` keywords with the same seeded check. `factor=(p,q)`
   keeps p × q of the 16×8 output fragments in each warp. [Peaks](draft_pr.md#performance-results)
6. **Optional reduction.** `warp_mma` is `@generated` only to splat its registers. Their
   counts and types are known in the `@eval` loop that defines its one caller, so a direct
   `ccall` there saves about three lines. Keep it only if the PTX of a 64×64×64 update is
   identical for every precision pair and the suite still passes.

```julia
using KernelAbstractions, Test
import CUDACore
include(".buildkite/check_sources.jl")
include("test/mxu_workgroup.jl")
@testset "H100 workgroup MXUs" begin
    workgroup_mxu_tests(CUDACore.CUDABackend, CUDACore.CuArray)
end
```

```bash
julia examples/tensor_matmul_benchmark.jl dense
```

Return the revision and working changes, versions, pass counts, the benchmark table, the
fastest launch parameters with their times, and `mma.sync` from the public kernel. Fill the
H100 row marked pending in the PR draft, for 512² and 4096². Its peaks are those of the SXM card. For a PCIe
card take them from the same NVIDIA page. [PR results](draft_pr.md#performance-results)
