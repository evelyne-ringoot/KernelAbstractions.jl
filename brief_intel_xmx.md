# Intel Max 1550 XMX adapter

Implement FP16 × FP16 → FP32 on a Data Center GPU Max 1550 through oneAPI.jl/Level Zero.
The existing kernel uses scalar arithmetic. Its 16×16 workgroup should run the same
64×64×64 `@mxumem` and `mxu_muladd!` on XMX. [Kernel example](examples/tensor_matmul.jl) · [MXU abstraction guidelines](MXU.md#reviewing-mxu-abstractions)

1. **Baseline.** Use the `er/tensorcore` revision containing the MXU implementation.
   Schedule builds and GPU runs on the destination cluster. Follow the oneAPI CI
   recipe for this checkout and `lib/KernelInterface`. Record `oneAPI.versioninfo()`
   and supported subgroup sizes. [CI setup](.buildkite/pipeline.yml#L224)
2. **Prove one instruction.** On a device reporting minimum subgroup width 16, require
   width 16 for the kernel. Try Intel's 8×16×16 FP16 multiply-accumulate. Each lane
   supplies eight FP16 bit patterns for A, eight 32-bit words packing B and eight FP32
   values from C. Check a nonuniform, seeded product against a CPU reference. Capture
   `OpSubgroupMatrixMultiplyAccumulateINTEL` in SPIR-V and `dpas` in Intel GPU assembly.
   If compilation fails, record whether Julia emission or driver compilation rejected it.
   [Operand layout](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroup_matrix_multiply_accumulate.html) · [SPIR-V instruction](https://github.khronos.org/SPIRV-Registry/extensions/INTEL/SPV_INTEL_subgroup_matrix_multiply_accumulate.html)
3. **Connect it to KA.** Gate `mxu_shapes` on device support and verified kernel subgroup
   width. Supply A/B layouts and packing, C coordinates and register type, and the native
   multiply. KA handles operand reads, C transfers, edge padding and the K loop. Add any missing
   intrinsic or subgroup-width binding to the backend. [Intel extension](ext/oneAPIExt.jl) · [Backend hooks](docs/src/implementations.md)

Run the shared suite before and after the patch from the checkout root.

```julia
using KernelAbstractions, Test
import oneAPI
include(".buildkite/check_sources.jl")
include("test/mxu_workgroup.jl")
@testset "Max 1550 workgroup MXUs" begin
    workgroup_mxu_tests(oneAPI.oneAPIBackend, oneAPI.oneArray)
end
```

Return the patch, versions, `dpas` from the public kernel, and results for all eight
global/shared placements, clipped tiles and repeated updates. Compare synchronized warm
times against the scalar baseline and oneMKL GEMM at the same size and precision. This
adapter is independent of PoCL CPU support. [Benchmark](examples/tensor_matmul_benchmark.jl)
