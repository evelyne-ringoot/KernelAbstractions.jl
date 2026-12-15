# Max 1550 handoff: verify the new adapter interface

The register adapters now supply three kinds of method instead of five. This changes
`ext/oneAPIExt.jl` and core code that every Intel kernel compiles. A B200 and PoCL have run it.
No Intel GPU has. Confirm that the Max 1550 still gives the same results and the same code.
[Cluster notes](stampede3.md) · [Intel adapter](ext/oneAPIExt.jl) · [MXU abstraction guidelines](MXU.md#reviewing-mxu-abstractions)

## What changed

- **C is a layout like A and B.** `mxu_operand(cfg, Val(:c), lane)` replaces
  `mxu_accumulator_position` and `mxu_accumulator_type`. [Loads and stores](src/mxu_lane.jl)
- **Core passes the lane to the layouts.** `mxu_lane(cfg)` is 64-bit in core, which keeps the
  NVIDIA code unchanged. The Intel adapter overrides it with its previous 32-bit expression.
- **`MXUVec{n, T}` in core** replaces each extension's own vector alias.
- **The software path uses the generic C load and store.** Its own two methods are gone, and its
  lane comes from `mxu_lane`. [Software path](src/mxu_fallback.jl)

A host without a GPU confirmed that all Intel layouts equal the previous formulas, for 16 and 32 lanes.

## What to test

Compare with `4ec32b2`, the revision before this change. Submit builds and runs as `pvc` jobs.

1. **Shared suite.** Run the block below on both revisions. Expect 131 checks before and 134
   after: three new checks cover the layouts of the 8×W×16 tile.
2. **Int32 software kernel.** This is the main risk. Intel's compiler has rejected this kernel
   before, with an undefined 64-bit `__spirv_IAddCarry`, after a small change in the same loop.
   The suite builds it. If it fails, restore the two `SoftMXU` methods `mxu_load_c` and
   `mxu_store!` from `4ec32b2` first, then its lane expression, and report which one fixes it.
3. **Generated code.** Compare the driver's assembly of the FP16 → FP32 public kernel on both
   revisions: the `dpas.8x8` count, the vector loads of A and B, and spills. They should match.
4. **Timings.** Run the dense sizes of the PR draft on both revisions in one job, with the
   defaults and with `workgroupsize=(16,16), tile=(128,128), factor=(4,2)`. Expect no change
   beyond the spread between runs.
5. **Optional: drop the override.** Delete `KA.mxu_lane(::XMX{W})` from the adapter, so Intel uses
   core's 64-bit lane. Keep the deletion only if steps 1, 3 and 4 give the same results.

```julia
using KernelAbstractions, Test
import oneAPI
include(".buildkite/check_sources.jl")
include("test/mxu_workgroup.jl")
@testset "Max 1550 workgroup MXUs" begin
    workgroup_mxu_tests(oneAPI.oneAPIBackend, oneAPI.oneArray)
end
```

## Report

Return the revision, versions, pass counts for both revisions, the instruction counts, the two
timing tables and the outcome of step 5. Update the Max 1550 check count and revision in the
[PR draft](draft_pr.md#testing). Replace its Max 1550 timings only if they changed. Delete this
brief once everything passes.
