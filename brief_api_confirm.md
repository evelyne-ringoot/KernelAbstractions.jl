# Confirming timings after the API change (AMD, Intel, H100)

`er/tensorcores` changes the MXU API. Check that on your device the suite passes and the tensor
kernel is no slower than before. Write the results into [the PR draft](draft_pr.md#performance-results).
Follow your device's brief for setup: [AMD and Intel](brief_hardware_agents.md) · [H100](brief_h100.md)

## What changed
- **API.** `a, b, c = @mxumem (TA, TC) (M, N, K)` declares three work areas: an `M×K` block of A,
  a `K×N` block of B and an `M×N` block of C. `K` is the step the user chooses.
  `mxu_load!(area, X)` puts a region in, `mxu_muladd!(c, a, b)` adds `a * b` to `c`,
  `mxu_store!(C, c)` writes C back, and `mxu_synchronize(a, b)` allows overwriting a loaded
  region. The one-call `mxu_muladd!(work, C, A, B)` is removed. [Kernel guide](docs/src/kernels.md)
- **Step.** `optimized_matmul!` takes a required `step`. The benchmark chooses it once per size
  in `matmul_step`: on register instructions, 32 for the 64×64 tile and 16 for 128×256.
  [Example](examples/tensor_matmul_optimized.jl) · [Benchmark](examples/tensor_matmul_benchmark.jl)
- **Whole-block reads.** Only Intel's column layout reads whole blocks with vector loads. Every
  other layout now uses bounds-checked reads, so the kernel compiles one K loop. This changes
  AMD's generated code. [Loads](src/mxu.jl)

## Run
1. **The MXU suite** and your CI target, as in your brief.
2. **The dense benchmark, before and after, on the same node:** revision `d387292` (old API),
   then `er/tensorcores`. Repeat both once in reverse order.
3. **A step sweep on the new revision.** `step` = 16, 32 and 64 at 512² and 4096², through
   `optimized_matmul!(backend, C, A, B; step)`. The steps in `matmul_step` were chosen on NVIDIA.
4. **The instruction mnemonic** from the public kernel (MFMA, DPAS/`sub_group_*_matrix_mad`, or
   `mma.sync`), and the registers and spills if your toolchain reports them.

## Report
- Pass counts, and the old/new benchmark table from step 2.
- Every size where the new revision is over 3% slower, with its generated code. This matters
  most on AMD, because of the whole-block read change.
- The fastest step per size. If it differs from `matmul_step`, give the change.
- H100 has no earlier row: fill its pending row from the new revision, and report the old
  revision's times next to it.
