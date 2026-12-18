# Wrapping the remaining matrix instructions in CUDA.jl and oneAPI.jl

AMDGPU.jl#1284, now merged, wraps three MFMA instructions. A fork branch wraps the 32 dense
ones whose element types Julia has, each run on hardware that has it. Do the same for CUDA.jl
(NVIDIA agent) and oneAPI.jl (Intel agent). The tables below list every instruction still to
be included. No KA code changes in this task.
[AMD branch](https://github.com/evelyne-ringoot/AMDGPU.jl/tree/er/mfma-cdna-extensions) · [Its test report](https://github.com/evelyne-ringoot/AMDGPU.jl/blob/er/mfma-cdna-extensions/MFMA_CDNA_TEST_REPORT.md) · [What each package lacks](intel_nvidia_matrix_instructions.md) · [Coverage table](draft_pr.md#instruction-coverage-of-the-backend-packages) · [Guidelines](MXU.md#reviewing-mxu-abstractions)

## Method, as done for AMD

1. **Start from the inventory.** It lists every instruction from the compiler's own
   definitions against what the package wraps. It was read from sources and nothing in it was
   compiled or run, so check a row before you rely on it.
2. **One table drives everything.** A constant lists input type, intrinsic suffix, targets
   and shapes. One `@eval` loop derives the fragment types, the register packing, the intrinsic
   name and the `mma` method from each row. [AMD table and loop](https://github.com/evelyne-ringoot/AMDGPU.jl/blob/er/mfma-cdna-extensions/src/device/gcn/mfma_cdna.jl)
3. **Existing calls keep their meaning.** One trailing argument selects another instruction
   and defaults to the old one. KA's adapter has to pass unchanged on your branch.
4. **Take the layout from the vendor's reference** and write it once, as index functions that
   loads and stores share.
5. **Test in three layers, all generated from the table.**
   - Host: the index functions against the reference formulas, transcribed separately.
   - Codegen: every instruction for every target that has it, its mnemonic exactly once.
   - Device: `D = A * B + C` compared with `==` on random small integers with a nonzero `C`,
     for both layouts and each memory type, one tile and one step, then several of each.
6. **No support check in the wrapper.** The table carries the targets. Measure what selecting
   an absent instruction does, one subprocess per case, and document it. On AMD the kernel
   fails to compile.
7. **Leave out, and list with the reason,** what needs an element type the package lacks or
   extra operands. Search the General registry before writing that Julia has no such type:
   Microfloats.jl and DLFP8Types.jl define FP8, FP6 and FP4. Ask before adding a dependency.
8. **Report per instruction and target** `run`, `compiled` or `–`. Check that the device test
   count is the one the table predicts, so nothing was skipped. Claim hardware only for what
   ran: AMD's branch excludes MI100, because none was available.
9. **Run the oldest Julia the package supports.** Julia's own LLVM has to know an intrinsic.
   On Julia 1.10 the instructions new in gfx950 failed with "unknown LLVM intrinsic".

## NVIDIA: CUDA.jl

Base on `main`. `WMMA` is already a table, `ops` in `CUDACore/src/device/intrinsics/wmma.jl`.
CUDA.jl has no `mma.sync` wrapper: KA calls `llvm.nvvm.mma.*` itself, with the register
packing and lane maps of the rows marked "move". Put those in a module beside `WMMA` as a
table, then add the rows marked "add". [KA's CUDA adapter](ext/CUDACoreExt.jl)

Every instruction CUDA.jl lacks, with the lowest compute capability that has it:

| Instruction | A, B → C | M×N×K | From | Do |
| --- | --- | --- | --- | --- |
| `wmma` `.satfinite` | S8, U8 → S32 | 16×16×16, 32×8×16, 8×32×16 | sm_72 | add, as a modifier like FP64's `rounding` |
| `wmma` | S4, U4 → S32 | 8×8×32 | sm_75 | later: 4-bit element type |
| `wmma` `xor.popc`, `and.popc` | B1 → S32 | 8×8×128 | sm_75, `and` sm_80 | later: 1-bit element type |
| `mma.sync` | FP16 → FP16 or FP32 | 8×8×4 | sm_70 | move |
| `mma.sync` | FP16 → FP16 or FP32 | 16×8×8 | sm_75 | move |
| `mma.sync` | FP16 → FP16 or FP32 | 16×8×16 | sm_80 | move |
| `mma.sync` | BF16 → FP32 | 16×8×8, 16×8×16 | sm_80 | move |
| `mma.sync` | TF32 → FP32 | 16×8×4, 16×8×8 | sm_80 | add |
| `mma.sync` | FP64 → FP64 | 8×8×4 | sm_80 | move |
| `mma.sync` | FP64 → FP64 | 16×8×4, 16×8×8, 16×8×16 | sm_90 | add |
| `mma.sync` | S8, U8 → S32, same sign | 8×8×16 | sm_75 | move |
| `mma.sync` | S8, U8 → S32, same sign | 16×8×16, 16×8×32 | sm_80 | move |
| `mma.sync` | S8 with U8, and `.satfinite` | the three shapes above | sm_75, sm_80 | add |
| `mma.sync` | S4, U4 → S32, with `.satfinite` | 8×8×32, 16×8×32, 16×8×64 | sm_75, sm_80 | later: 4-bit element type |
| `mma.sync` `xor.popc`, `and.popc` | B1 → S32 | 8×8×128, 16×8×128, 16×8×256 | sm_75, sm_80 | later: 1-bit element type |
| `mma.sync` | FP8 E4M3, E5M2 → FP32 | 16×8×32 | sm_89 | later: FP8 element type |
| `mma.sync` | FP8 → FP16 or FP32 | 16×8×16, and FP16 at 16×8×32 | sm_89 or sm_120, PTX notes disagree | later: FP8 element type |
| `mma.sync` `kind::f8f6f4` | FP8, FP6, FP4 → FP16 or FP32 | 16×8×32 | sm_120a | later: element types |
| `mma.sync` block scale | MX FP8, FP6, FP4 → FP32 | 16×8×32, 16×8×64 | sm_120a | later: scale operands |
| `mma.sp`, `sp::ordered_metadata` | FP16, BF16 | 16×8×16, 16×8×32 | sm_80 | later: metadata operand |
| same | TF32 | 16×8×8, 16×8×16 | sm_80 | later |
| same | S8, U8 and S4, U4 | 16×8×32, 16×8×64 and 16×8×64, 16×8×128 | sm_80 | later |
| same | FP8, `f8f6f4`, block scale | 16×8×64, 16×8×128 | sm_89, sm_120a | later |
| `ldmatrix`, `stmatrix`, `movmatrix` | fragment loads and stores | | sm_75, sm_90 | later: not a multiply |
| `wgmma.mma_async`, also `.sp` | FP16, BF16, TF32, FP8, S8, U8, B1 | 64×N×K, N from 8 to 256 | sm_90a | later: no LLVM intrinsic, inline PTX only |
| `tcgen05.mma` | FP16, BF16, TF32, FP8, FP6, FP4, S8, U8, block scale, sparse | M of 64 or 128, N up to 256 | sm_100a | later: KA issues `kind::f16` as inline PTX |

`wmma` TF32 16×16×8 and FP64 8×8×4 are on `main` and not yet in a release.

- **Codegen needs no hardware.** Use `CUDA.code_ptx(...; arch=sm"80")` with `@filecheck`, as
  the `TF32 codegen` test of `test/core/device/intrinsics/wmma.jl` does.
- **Device.** Run each instruction on a GPU that has it and mark the rest `compiled`.

## Intel: oneAPI.jl

Base on oneAPI.jl `main`, which has #815 since `e6b6aa9`. SPIR-V has one instruction: M is
the length of the result vector, N the sub-group width, K a constant operand, and flags give
the element types. So a row is input type, accumulator type, flags, K and register types,
for M in 1, 2, 4 and 8. Derive the mangled `__spirv_SubgroupMatrixMultiplyAccumulateINTEL`
name from the register types.
[Present wrapper](https://github.com/JuliaGPU/oneAPI.jl/blob/78fb960f28c16f731ab1500978108beddd4785b8/src/device/matrix.jl)

Every `dpas` form oneAPI.jl lacks. It has FP16 → FP32 at 8×16×16 on Xe-HPC only:

| A, B → C | M×N×K | Hardware | Do |
| --- | --- | --- | --- |
| FP16 → FP32 | 1, 2 or 4 ×16×16 | Xe-HPC | add |
| FP16 → FP16 | 1, 2, 4 or 8 ×16×16 | Xe-HPC | add |
| BF16 → FP32, BF16 → BF16 | 1, 2, 4 or 8 ×16×16 | Xe-HPC | add |
| S8, U8 → S32, four sign pairings | 1, 2, 4 or 8 ×16×32 | Xe-HPC | add |
| TF32 → FP32 | 1, 2, 4 or 8 ×16×8 | Xe-HPC from PVC-XT B0 | add |
| S4, U4 → S32, four sign pairings | 1, 2, 4 or 8 ×16×64 | Xe-HPC | later: 4-bit element type |
| the rows above, without TF32 and FP16 → FP16 | N = 8 | Xe-HPG, Arc A-series | later: no device to run |
| the rows above | N = 16 | Xe2, Xe3, Xe3P | later: no device to run |
| the rows above at sub-group size 32 | M×16×K | Xe-HPC and later | later: the Max 1550's IGC 2.11.37 rejects it |
| any row on Windows or the LTS driver | | | later: the shape query returns `()` |
| FP8 E4M3, E5M2 → FP32 or BF16 | 1, 2, 4 or 8 ×16×32 | Xe3P | not reachable: flags missing from LLVM's SPIR-V back end |
| FP4 → FP32 or BF16 | 1, 2, 4 or 8 ×16×64 | Xe3P | not reachable: same |
| `bdpas`, block scaled | 8×16×K | Xe3P | not reachable: no published SPIR-V extension |
| S2, U2 and mixed integer widths → S32 | K = 32 or 64 | all | not reachable: no SPIR-V flag |
| `dpasw` | 2, 4 or 8 ×8×K | Xe-HPG | not reachable: no SPIR-V instruction |
| M = 3, 5, 6, 7 | | all | not reachable: IGC rejects them |

- **Probe each row in its own subprocess** before adding it to `subgroup_matrix_shapes`.
  IGC can end the process on a form it rejects (intel/intel-graphics-compiler#452).
- **No cross-compilation.** IGC compiles for the device present. The codegen layer is the
  SPIR-V of both emitters, as `test/device/matrix.jl` checks it, and `dpas` in the driver's
  assembly on the Max 1550.
- **The shape query offers a row only on devices that ran it.** That is the Max 1550.

## Report

Keep the work on a branch based as above, with a test report at its root like AMD's. Push it
to a fork only when asked. Return the revision, versions, test counts per device and what
you left out, with the reasons. In the [coverage table](draft_pr.md#instruction-coverage-of-the-backend-packages)
replace "missing" with what ran where. Delete your section of this brief when it is done.
