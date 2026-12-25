# Re-running after the Max 1550 changes (NVIDIA, AMD)

The Max 1550 work changed the shared reads and the example's K loop. Re-run the suite and the
timings on your device and write the results into [the PR draft](draft_pr.md#performance-results).
Follow the [hardware brief](brief_hardware_agents.md) for setup. The draft describes only the
current API: record this revision's numbers, not comparisons with older revisions.

## What changed
- **Whole-block reads.** `mxu_load!` decides once per load, not once per piece, whether a block
  of A or B that fills the declared shape is read without per-element checks. A unit without a
  piece reads the last one, so that its reads stay inside the region. This changes the generated
  code of every register layout. [Loads](src/mxu_workgroup.jl)
- **The example's K loop.** A whole step is a range of constant length, `step_axis`, so the
  checks of its loads move out of the loop. [Example](examples/tensor_matmul_optimized.jl)
- **Intel only.** Workgroups of up to 512 work-items get 256 registers per thread.
  [Intel source](ext/oneAPIExt.jl)

## Run
1. **The MXU suite** and your CI target, as in your brief.
2. **The dense benchmark** on `er/tensorcores` with the fastest parameters of the sweep (step 3)
   for each size, and `optimized_matmul!` with the same parameters on `2a00ef8`, the revision
   before these changes, on the same node, each in its own process. The benchmark has no default
   parameters. Repeat both once in reverse order. On AMD,
   run `dense` mode's procedure with `ROCArray` inputs and rocBLAS, as the draft's Method says.
3. **A full parameter sweep on `er/tensorcores`** at 512² and 4096², through
   `optimized_matmul!(backend, C, A, B; step, workgroupsize, tile, factor)`: every `workgroupsize`
   of (8, 8), (16, 16), (32, 16) and (32, 32) the device allows, every `tile` of (32, 32),
   (64, 32), (64, 64), (128, 64), (128, 128), (128, 256), (256, 128) and (256, 256), every
   `factor` (p, q) with p and q in 1, 2, 4 and 8 that the tile accepts, and `step` 16, 32 and 64,
   plus 128 on the native paths of B200 and Hopper. Check every result exactly against the CPU,
   and count the combinations that fail to compile or launch. Time the fastest five per size
   again with 17 launches after five warmups, each in its own process. The Max 1550 swept 330
   combinations per size, a subset of this grid.
4. **The instruction mnemonic** from the public kernel (MFMA or `mma.sync`, `wgmma`, `tcgen05`),
   and the registers and spills if your toolchain reports them.

## Report
- Pass counts, and the fastest launch of the sweep per size, into the draft: its parameters in
  the [launch table](draft_pr.md#method) and its time in the performance table, marked "the
  fastest launch of the sweep" in the software table. Vendor and previous KA times come from
  the benchmark.
- Every size where `er/tensorcores` is over 10% slower than `2a00ef8`, with its generated code,
  to the user and not into the draft. Differences under 10% are noise.
- Any wrong result, with its input and first differing coordinate.
