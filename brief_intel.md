# Max 1550 handoff: oneAPI.jl#815 moved to `78fb960`

The PR draft's Intel results used oneAPI.jl#815 at `b9b46a3` with two local edits. The PR's new
commit makes the first edit unnecessary. Confirm on the Max 1550 that the new head with only the
second edit gives the same results. No Intel GPU has run it.
[Cluster notes](stampede3.md) · [Dependencies](draft_pr.md#dependencies) · [Intel adapter](ext/oneAPIExt.jl)

## What changed

- **oneAPI.jl `78fb960`.** `subgroup_matrix_shapes` now admits a system NEO from build 33578, on
  Linux with `ONEAPI_LTS` off. `oneL0.bundled_driver` is gone. This replaces the draft's edit of
  `src/compiler/compilation.jl`.
- **Still needed.** The draft's `sub_group_size` edit of `src/oneAPIKernels.jl`, lines 119–122.
- **KA.** Since `fd541da` only the AMD adapter, the AMD device match in the shared suite and docs
  changed. Nothing that an Intel kernel compiles.

## What to verify

Use oneAPI.jl at `78fb960` with the one edit and the system driver. Submit builds and runs as `pvc` jobs.

1. **Shape query.** `oneAPI.subgroup_matrix_shapes(oneAPI.device(), Float16, Float32) == ((8, 16, 16),)`.
2. **Shared suite.** The block below passes 134 checks, as before.
3. **Generated code.** The driver's assembly of the FP16 → FP32 public kernel still shows `dpas.8x8`.
4. **Timings.** The dense sizes of the PR draft, with the defaults and with
   `workgroupsize=(16,16), tile=(128,128), factor=(4,2)`, stay within the spread between runs.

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

Return the revision, versions, the pass count and the two timing tables. In the
[PR draft](draft_pr.md#dependencies) set Intel to `78fb960` with one edit and delete the first
edit. Replace its Max 1550 timings only if they changed. Delete this brief once everything passes.
