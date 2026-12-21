# Validating workgroup MXUs on hardware

Start with the AMD GPU run below. This branch has register adapters for RDNA 3 and CDNA 2–4.
The prototype produced WMMA/MFMA assembly offline. The next evidence needed is a correct
matrix product and the corresponding instruction from the same kernel on a physical GPU.
[MXU abstraction guidelines](MXU.md#reviewing-mxu-abstractions) · [AMD adapter](ext/AMDGPUExt.jl) · [Current validation results](draft_pr.md#hardware-and-testing)

Use the `er/tensorcores` revision. The caller declares `a, b, c = @mxumem (TA, TC) (M, N, K)`,
selects the regions and loops over its K steps with `mxu_load!`, `mxu_muladd!(c, a, b)` and a
final `mxu_store!(C, c)`. These retain every output fragment a wave owns across the steps.
WMMA and MFMA each describe one register layout. The shared loader reads a row of A
and a column of B through that layout. Use distinct, nonsymmetric A and B to check both.
[Kernel guide](docs/src/kernels.md) · [Resident accumulator example](examples/tensor_matmul_optimized.jl) · [Shared C example](examples/tensor_matmul_shared.jl)

## AMD targets

| Device selected by AMDGPU | Inputs → accumulator | Expected instruction |
| --- | --- | --- |
| RDNA 3, `gfx11*`, wave32 | FP16 or BF16 → FP32 | `v_wmma_`, 16×16×16 |
| MI200/MI300/MI350, `gfx90a`, `gfx94*` or `gfx95*`, wave64 | FP16 or BF16 → FP32 | `v_mfma_`, 16×16×16 |
| Same MI200/MI300/MI350 | FP32 → FP32 | `v_mfma_`, 16×16×4 |
| Other AMD targets, including gfx908 and gfx12 | Supported software pairs | Scalar fallback |

## Set up the ROCm job

Run from the repository root in a scheduled AMD GPU allocation. Submit setup, builds and
device runs through the cluster scheduler. Use one Julia process at a time. The following
matches the Buildkite dependency setup. Use a disposable copy of the working tree because
the CI helper recreates `.backend/`. CI covers Julia 1.10 and 1.13. [ROCm CI job](.buildkite/pipeline.yml) · [Source check](.buildkite/check_sources.jl)

```bash
mkdir -p ./tmp
export JULIA_PROJECT="$(mktemp -d "$PWD/tmp/amd-env.XXXXXX")"
export JULIA_NUM_PRECOMPILE_TASKS=1 JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
julia -e 'using Pkg; Pkg.develop([PackageSpec(path=pwd()), PackageSpec(path=joinpath(pwd(), "lib", "KernelInterface"))])'
julia -e 'using Pkg; Pkg.add(url="https://github.com/JuliaGPU/AcceleratedKernels.jl", rev="main")'
julia .buildkite/develop_backend.jl https://github.com/JuliaGPU/AMDGPU.jl main
```

This branch is on KernelInterface 0.4, and AMDGPU.jl's `main` has
[AMDGPU.jl#1284](https://github.com/JuliaGPU/AMDGPU.jl/pull/1284). MI210, MI250, MI300X and MI350X ran this tree on
2026-12-18 with AMDGPU.jl `main` at `96c2802`, before the API change. After it, at `05bf345`, the four pass the suite
but the tensor kernel is 1.9 to 2.7 times as slow; `56b4018` restores the reads without bounds checks.
[Before and after](draft_pr.md#amd-before-and-after-the-api-change)
The same four ran the KernelInterface 0.5 integration on 2026-12-18. That integration, with its own setup, is now on the branch `er/tensorcores_intel_ki05`.
[Dependencies](draft_pr.md#dependencies)

## Verify the numerical result and the instruction

Run this Julia block in the environment above, from the repository root. It checks the
active device against the table, captures assembly while launching the public kernel, and
compares every output with a seeded CPU reference. The unequal rows and columns exercise
the lane mapping. Save the printed instructions with the job log.

```julia
using KernelAbstractions, Test
import AMDGPU
include(".buildkite/check_sources.jl")
include("test/mxu_workgroup.jl")

gpu = AMDGPU.ROCBackend()
dev = AMDGPU.device()
arch, wave = AMDGPU.HIP.gcn_arch(dev), AMDGPU.HIP.wavefrontsize(dev)
wmma = startswith(arch, "gfx11") && wave == 32
mfma = startswith(arch, r"gfx9(0a|4|5)") && wave == 64
AMDGPU.versioninfo()
@show arch wave

@testset "Instruction and result for $TA on $arch" for TA in (Float16, AMDGPU.BFloat16, Float32)
    native = mfma || (wmma && TA !== Float32)
    shape = TA === Float32 ? (16, 16, 4) : (16, 16, 16)
    @test KernelAbstractions.mxu_shapes(gpu, TA, Float32) == (native ? (shape,) : ())

    a = TA[mod(3i + k, 7) - 3 for i in 1:16, k in 1:16]
    b = TA[mod(k + 2j, 5) - 2 for k in 1:16, j in 1:16]
    seed = Float32[2i - j for i in 1:16, j in 1:16]
    A, B, C = AMDGPU.ROCArray.((a, b, seed))
    kernel = workgroup_mxu_simple!(gpu, (16, 16))
    assembly = sprint() do io
        KernelAbstractions.@device_code_native io=io dump_module=true kernel(C, A, B, Val((64, 64, 64)); ndrange=(16, 16))
    end
    synchronize(gpu)
    @test Array(C) == seed + Float32.(a) * Float32.(b)
    instructions = filter(line -> occursin(r"\bv_(wmma|mfma)_", line), split(assembly, '\n'))
    if native
        @test any(line -> occursin(wmma ? "v_wmma_" : "v_mfma_", line), instructions)
        foreach(println, unique(strip.(instructions)))
    else
        @test isempty(instructions)
    end
end

@testset "Workgroup MXUs on AMD" begin
    workgroup_mxu_tests(AMDGPU.ROCBackend, AMDGPU.ROCArray)
end
```

The C layout moved into `mxu_operand(cfg, Val(:c), lane)` and the lane is read once per layout
through `mxu_lane`. The AMD layouts were compared with the previous formulas on a host without a
GPU, and MI210, MI250, MI300X and MI350X have run them on KernelInterface 0.4. Every MFMA multiply now calls
`MFMA_CDNA.mma` from [AMDGPU.jl#1284](https://github.com/JuliaGPU/AMDGPU.jl/pull/1284), which wraps FP16, BF16
and FP32 inputs and is merged as `9f6f54b`. No RDNA 3 card has run the adapter.

The shared suite covers all eight global/shared placements of A, B and C, full and clipped
tiles, repeated updates, strided views, workgroup geometry and precision selection. The ROCm
CI test runs the single-update, shared-C and resident-C examples. Run the CI target and benchmark in the
same environment. A zero throughput entry means its numerical check failed.
[Shared suite](test/mxu_workgroup.jl) · [Example selection](test/examples.jl) · [Benchmark](examples/tensor_matmul_benchmark.jl)

```bash
julia -e 'using Pkg; check=abspath(".buildkite/check_sources.jl"); Pkg.test("AMDGPU"; test_fn=() -> include(check), test_args=["kernelabstractions","kernelinterface"])'
julia examples/tensor_matmul_benchmark.jl 'using AMDGPU; AMDGPU.ROCBackend()' 4096
```

## NVIDIA

Follow the CUDA CI recipe and add cuBLAS. Precompile on a node with the NVIDIA driver, because
CUDA.jl selects its toolkit then. Run the suite with `import CUDACore` and
`workgroup_mxu_tests(CUDACore.CUDABackend, CUDACore.CuArray)`, then
`julia examples/tensor_matmul_benchmark.jl dense`. On `sm_90a` the suite expects `wgmma` for
whole-workgroup FP16 tiles; only an H200 has run it. [CI setup](.buildkite/pipeline.yml)

## Open code reductions

- **`warp_mma` without `@generated`.** It is generated only to splat its registers, whose counts
  and types are known in the `@eval` loop that defines its one caller. A direct `ccall` there
  saves about three lines. Keep it only if the PTX of a 64×64×64 update is identical for every
  precision pair and the suite still passes. [CUDA source](ext/CUDACoreExt.jl)

## Report

Record the revision and working changes, Julia, AMDGPU and ROCm versions, GPU model,
`gfx` target and wave width. Include pass/fail counts, the instruction for each native
precision pair, the benchmark table and missing coverage. On a mismatch, keep the input,
first differing coordinate and generated code with the job log. Report fallback and
native results separately. [PR testing and results](draft_pr.md#hardware-and-testing)

The same public kernel and numerical suite are the entry points on other devices. The
PR records the NVIDIA paths tested and what Metal, Intel XMX, OpenCL and PoCL CPU matrix
units need next. The backend guide describes how to add an instruction. Device-specific
observations from the earlier subgroup prototype are archived.
[PR proposals](draft_pr.md#future-extensions) · [Backend guide](docs/src/implementations.md) · [Prototype hardware notes](https://github.com/evelyne-ringoot/KernelAbstractions.jl/blob/6c53d05a0ab50d8a410f06a23dbfe2072fbeb0c8/brief_hardware_agents.md)
