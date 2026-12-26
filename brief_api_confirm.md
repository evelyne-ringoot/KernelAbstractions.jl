# Re-running after the Max 1550 changes (NVIDIA, AMD, Intel)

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
- **NVIDIA B loads.** On `mma.sync`, each FP16, BF16, Int8 and UInt8 B register is read with one
  32-bit load when the B region allows 4-byte aligned reads, and element by element otherwise.
  This changes the register path's code on every NVIDIA GPU, including Hopper's `mma.sync`.
  [Loads](src/mxu.jl) · [CUDA source](ext/CUDACoreExt.jl)
- **Launch parameters.** `optimized_matmul!` and the benchmark have no defaults: pass
  `step`, `workgroupsize`, `tile` and `factor`.
- **Unit grid.** The units form a grid over the block tile's p×q blocks of instruction tiles, and
  each unit loads A once per row of its blocks and B once per column. Where a unit holds several
  blocks, this changes the generated code on every device. [Assignment](src/mxu_workgroup.jl)
- **The example's whole steps.** Each whole step loads A and B, then multiplies; the next step's
  loads no longer precede the previous multiply. This changes the code of every launch on every
  device, so the Max 1550 re-runs its timings too. [Example](examples/tensor_matmul_optimized.jl)
- **Compile time.** Two closures that run once per block are compiled once, not once per block
  (`Base.@constprop :none`). On AMD and Intel this moves instructions and spills slightly.
  [Assignment](src/mxu_workgroup.jl) · [Lane blocks](src/mxu_lane.jl)
- **Intel only.** Workgroups of up to 512 work-items get 256 registers per thread.
  [Intel source](ext/oneAPIExt.jl)

## Run
1. **The MXU suite** and your CI target, as in your brief. Use one Julia version, 1.13, for the
   suite and every timing below, as the RTX PRO and B200 did, so that all devices compare on one
   version.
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

## Hopper
From the H100 NVL and H200 runs. [Their results](draft_pr.md#performance-results)
- **Expected.** 307 suite checks at `b67bb3d`. `wgmma` m64n32k16 from 512² to 2048² and m64n256k16 at 4096²,
  without spills. 256×256 tiles with 512 or 1,024 work-items at steps 16 and 32 use `mma.sync`,
  because `wgmma`'s accumulators would not fit the registers; if they fail in `ptxas`, the tree
  predates that fix. `wgmma` ignores the factor, so launches that differ only in it time alike.
- **Long compiles.** (8, 8) workgroups with tiles of 128×128 and larger can compile for more than
  15 minutes. Give each combination a time limit and count these apart from failures.
- **Peaks.** The draft lists H100 NVL and H200. An H100 SXM has 989.5 TFLOP/s of dense FP16 and
  67 of FP32.
- **Timing.** Record the node and the GPU clocks. On H200s, cuBLAS took 228 to 409 µs at 4096²
  on different nodes, and on one node the default launch took 15% longer in the benchmark, which
  interleaves the three columns, than alone. The draft's H200 row times each kernel alone, at the
  full 1,980 MHz. On a shared preemptable H100 node the GPU was idle most of the time and the
  timings were unusable: check that the median is close to the minimum.
- **Setup.** Nodes with different drivers need separate compiled caches, for instance one
  `JULIA_DEPOT_PATH` entry per driver. In a copied environment, Julia 1.13's `Pkg.test` requires
  the `[sources]` paths of Project.toml to match the Manifest's.

## Results

| Device | Suite | CI target | Sweep | Over 10% slower than `2a00ef8` | Instruction and registers at 4096² |
| --- | --- | --- | --- | --- | --- |
| MI210 | 146 of 146 | 13,102 passed, 4 broken | 1,140 of 1,140 exact | no size | `v_mfma_f32_16x16x16f16`, 236 VGPRs, no spills |
| MI250, one die | 146 of 146 | 13,102 passed, 4 broken | 1,140 of 1,140 exact | no size | `v_mfma_f32_16x16x16f16`, 236 VGPRs, no spills |
| MI300X | 146 of 146 | 13,102 passed, 4 broken | 1,140 of 1,140 exact | no size | `v_mfma_f32_16x16x16_f16`, 256 VGPRs and 244 AGPRs, 26 SGPR spills, no scratch |
| MI350X | 146 of 146 | 13,102 passed, 4 broken | 1,140 of 1,140 exact | no size | `v_mfma_f32_16x16x16_f16`, 256 VGPRs and 162 AGPRs, no spills |

AMD ran `96bde4a` on Julia 1.13.4; the fastest launches and their times are in the draft. "Broken"
counts tests marked as expected failures. On MI350X, the draft's earlier 4096² launch, `(16, 16)`,
`(256, 256)`, `(8, 4)`, step 16, runs 40% slower since the whole-step change: the compiler moves
one block's B loads after the wait for A, so each step waits twice. The sweep's fastest launch is as
fast as before.
