# Wrapping the remaining matrix instructions in CUDA.jl and oneAPI.jl

AMDGPU.jl#1284, now merged, wraps three MFMA instructions. A fork branch wraps the 19 dense
single-block ones whose element types Julia has, each run on hardware that has it. Do the same for CUDA.jl
(NVIDIA agent) and oneAPI.jl (Intel agent). The tables below list every instruction still to
be included. No KA code changes in this task.
[AMD branch](https://github.com/evelyne-ringoot/AMDGPU.jl/tree/er/mfma-cdna-extensions) · [AMDGPU.jl#1313](https://github.com/JuliaGPU/AMDGPU.jl/pull/1313) · [Coverage table](draft_pr.md#instruction-coverage-of-the-backend-packages) · [Guidelines](MXU.md#reviewing-mxu-abstractions)

## Method, as done for AMD

1. **Start from the tables below.** Every row was checked against the vendor's documentation,
   the compiler and the package on 2026-12-18. Nothing in them was compiled or run, so compile a
   row before you rely on it. [Sources](#sources)
2. **One table drives everything.** A constant lists input type, intrinsic suffix, targets
   and shapes. One `@eval` loop derives the fragment types, the register packing, the intrinsic
   name and the `mma` method from each row. [AMD table and loop](https://github.com/evelyne-ringoot/AMDGPU.jl/blob/er/mfma-cdna-extensions/src/device/gcn/mfma_cdna.jl)
3. **Existing calls keep their meaning.** One trailing argument selects another instruction
   and defaults to the old one. KA's adapter has to pass unchanged on your branch. On
   oneAPI.jl that check also needs the edit under [Dependencies](draft_pr.md#dependencies).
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
7. **Leave out, and list with the reason.** `datatype NA` means that neither Julia nor the
   package has the element type. Search the General registry before writing that: Microfloats.jl
   defines FP8, FP6 and FP4, and DLFP8Types.jl defines FP8. Ask before adding a dependency.
8. **Report per instruction and target** `run`, `compiled` or `–`. Check that the device test
   count is the one the table predicts, so nothing was skipped. Claim hardware only for what
   ran: AMD's branch excludes MI100, because none was available.
9. **Run the oldest Julia the package supports.** A `ccall("llvm...", llvmcall, ...)` needs an
   intrinsic that Julia's own LLVM knows: on AMD the instructions new in gfx950 failed on Julia
   1.10 with "unsupported call to an unknown LLVM intrinsic". CUDA.jl writes the PTX with a
   separate LLVM 23, and `@typed_ccall` reaches an intrinsic that only that LLVM knows: KA's
   B200 run called `llvm.nvvm.tcgen05.ld` and `.st` that way on Julia 1.13, whose LLVM 20 lacks
   them.

## NVIDIA: CUDA.jl

Base on `main`. `WMMA` is already a table, `ops` in `CUDACore/src/device/intrinsics/wmma.jl`.
CUDA.jl has no `mma.sync` wrapper: KA calls `llvm.nvvm.mma.*` itself, with the register
packing and lane maps of the rows marked "move". Put those in a module beside `WMMA` as a
table, then add the rows marked "add". [KA's CUDA adapter](ext/CUDACoreExt.jl)

Every multiply instruction CUDA.jl lacks, with the lowest compute capability that has it:

| Instruction | A, B → C | M×N×K | From | Do |
| --- | --- | --- | --- | --- |
| `wmma` `.satfinite` | S8, U8 → S32 | 16×16×16, 32×8×16, 8×32×16 | sm_72 | add (as a flag on the existing row, like FP64's `rounding`) |
| `wmma` | S4, U4 → S32, with `.satfinite` | 8×8×32 | sm_75 | datatype NA |
| `wmma` `xor.popc`, `and.popc` | B1 → S32 | 8×8×128 | sm_75, `and` sm_80 | datatype NA |
| `mma.sync` | FP16 → FP16 or FP32 | 8×8×4 | sm_70 | move |
| `mma.sync` | FP16, with A or B stored by columns, or with C in FP16 and D in FP32 | 8×8×4 | sm_70 | add |
| `mma.sync` | FP16 → FP16 or FP32 | 16×8×8 | sm_75 | move |
| `mma.sync` | FP16 → FP16 or FP32 | 16×8×16 | sm_80 | move |
| `mma.sync` | BF16 → FP32 | 16×8×8, 16×8×16 | sm_80 | move |
| `mma.sync` | TF32 → FP32 | 16×8×4, 16×8×8 | sm_80 | add |
| `mma.sync` | FP64 → FP64 | 8×8×4 | sm_80 | move |
| `mma.sync` | FP64 → FP64 | 16×8×4, 16×8×8, 16×8×16 | sm_90 | add |
| `mma.sync` | S8, U8 → S32, same sign | 8×8×16 | sm_75 | move |
| `mma.sync` | S8, U8 → S32, same sign | 16×8×16, 16×8×32 | sm_80 | move |
| `mma.sync` | S8 with U8, and `.satfinite` | 8×8×16, 16×8×16, 16×8×32 | sm_75, sm_80 | add |
| `mma.sync` | S4, U4 → S32, same or mixed sign, with `.satfinite` | 8×8×32, 16×8×32, 16×8×64 | sm_75, sm_80 | datatype NA |
| `mma.sync` `xor.popc`, `and.popc` | B1 → S32 | 8×8×128, 16×8×128, 16×8×256 | sm_75, sm_80 | datatype NA |
| `mma.sync` | FP8 E4M3, E5M2 → FP32 | 16×8×32 | sm_89 | datatype NA |
| `mma.sync` | FP8 E4M3, E5M2 → FP16 or FP32 | 16×8×16, and FP16 at 16×8×32 | sm_89 by the PTX note and LLVM, not assembled | datatype NA |
| `mma.sync` `kind::f8f6f4` | FP8, FP6, FP4 → FP16 or FP32 | 16×8×32 | sm_120a, sm_120f | datatype NA |
| `wgmma.mma_async` | FP16 → FP32, A and B from shared memory | 64×N×16, N from 8 to 256 | sm_90a | move (KA writes it as PTX text, LLVM has no function for it) |
| `wgmma.mma_async` | FP16 → FP16, BF16 → FP32, A from registers | 64×N×16, N from 8 to 256 | sm_90a | add (as PTX text, LLVM has no function for it) |
| `wgmma.mma_async` | TF32 → FP32 | 64×N×8, N from 8 to 256 | sm_90a | add (as PTX text, LLVM has no function for it) |
| `wgmma.mma_async` | S8, U8 → S32, same or mixed sign, with `.satfinite` | 64×N×32, N of 8, 16, 24, 32, then steps of 16 | sm_90a | add (as PTX text, LLVM has no function for it) |
| `wgmma.mma_async` | FP8 → FP16 or FP32 | 64×N×32, N from 8 to 256 | sm_90a | datatype NA |
| `wgmma.mma_async` `and.popc` | B1 → S32 | 64×N×256, N of 8, 16, 24, 32, then steps of 16 | sm_90a | datatype NA |
| `tcgen05.mma` | FP16 → FP32 | M of 64 or 128, N from 8 to 256 | sm_100a, sm_110a | move (KA writes it as PTX text) |
| `tcgen05.mma` | FP16 → FP16, BF16 → FP32, TF32 → FP32 | M of 64 or 128, N from 8 to 256 | sm_100a, sm_110a | add |
| `tcgen05.mma` | S8, U8 → S32 | M of 64 or 128, N of 8, 16, 24, 32, then steps of 16 | sm_100a, sm_110a | add |
| `tcgen05.mma` | FP8, FP6, FP4 → FP16 or FP32 | M of 64 or 128, N from 8 to 256 | sm_100a, sm_110a | datatype NA |

`wmma` TF32 16×16×8 and FP64 8×8×4 are on `main` and not yet in a release.

Future work, not in this task and not in the table, because the call differs from a plain dense multiply:

- **Sparse multiplies.** `mma.sp` and `mma.sp::ordered_metadata` from sm_80, for FP16, BF16,
  TF32, S8 and U8 at 16×8 with twice the K of the dense forms, and the sparse forms of
  `wgmma.mma_async` and `tcgen05.mma`. A is stored without its zeros, which are half of every
  row, so the call needs their positions as two more inputs: a 32-bit word and a constant.
- **Fragment loads and stores.** `ldmatrix`, `stmatrix` and `movmatrix`.
- **Block-scaled multiplies.** `mma.sync` block scale for MX FP8, FP6 and FP4 → FP32 at 16×8×32,
  and FP4 at 16×8×64, on sm_120a and sm_120f, and `tcgen05.mma` block scale with M of 128 on
  sm_100a and sm_110a. Each block of values shares one multiplier, stored apart from the values,
  and the instruction takes the multipliers of A and of B as extra arguments. Also `datatype NA`.

[All three in the PR draft's future extensions](draft_pr.md#future-extensions)

Notes on the table (for the agent implementing this):

- **Intrinsics new in LLVM 22.** FP64 at 16×8×K, `tcgen05.mma` and every FP8, FP6 and FP4 form.
  A `ccall(..., llvmcall, ...)`, as `WMMA` and KA's `mma.sync` code use, fails for them on Julia
  1.10 to 1.13. Use `@typed_ccall`, as KA does for `tcgen05.ld` and `.st`.
- **`wgmma.mma_async` and `tcgen05.mma` are more than a table row.** Several warps issue them
  together, B is read from shared memory, and they need their helper instructions. KA's adapter
  has those of `tcgen05`: allocation, loads, stores, commit, fences and waits. For `wgmma` it
  has the fence, commit and wait.
- **`tcgen05.mma` may not need PTX text.** LLVM 22 and later have `llvm.nvvm.tcgen05.mma.shared`
  and `.tensor`, with the kind, the group and the collector as constants. Nobody has compiled
  that call from Julia yet. Try it first.
- **Variants of `tcgen05.mma`.** `cta_group::2` gives M of 128 or 256 and `.ws` gives M of 32,
  64 or 128. There are also `.disable_output_lane`, `.scale_d` and `.ashift`.
- **Targets.** The FP16, BF16, TF32 and FP8, FP6, FP4 forms of `tcgen05.mma` also run on the
  sm_100f and sm_110f families, S8 and U8 do not. For S8 and U8 in `wgmma.mma_async`, PTX gives
  the largest N as 224 in one place and 256 in another. LLVM differs from PTX twice: it accepts
  BF16 and TF32 at 16×8×8 from sm_75, and wants sm_80 for B1 at 8×8×128.
- **Codegen needs an NVIDIA GPU, but not one that has the instruction.** Use
  `CUDA.code_ptx(...; arch=sm"80")` with `@filecheck`, as the `TF32 codegen` test of
  `test/core/device/intrinsics/wmma.jl` does, or `launch_or_compile` in the same file, which
  also assembles the PTX. Both ask for the device.
- **Device.** Run each instruction on a GPU that has it and mark the rest `compiled`.

## Intel: oneAPI.jl

**Mostly done for Xe-HPC** in [oneAPI.jl#848](https://github.com/JuliaGPU/oneAPI.jl/pull/848), approved
2026-12-24: the FP16, BF16 and same-sign S8 and U8 rows marked `add` below, at 1, 2, 4 or 8 rows, also
reported by `subgroup_matrix_shapes`. The maintainer dropped TF32, which needs a PVC-XT B0 to C0 check,
and the mixed-sign 8-bit pairings, which the query's single input type can't describe; those two `add`
rows remain. The reworked PR has not run here; the earlier version passed 200/200 on a Max 1550.

Base on oneAPI.jl `main`, which has #815 since `e6b6aa9` and is on KernelInterface 0.5 since
`ea6c6e5`, which KA's branch is not: for step 3, compare the old call's generated code instead. SPIR-V has one instruction: M is
the length of the result vector (a scalar for M = 1), N the sub-group width, K a constant operand, and flags give
the element types. So a row is input type, accumulator type, flags, K and register types,
for M in 1, 2, 4 and 8, the only values IGC accepts. Derive the mangled `__spirv_SubgroupMatrixMultiplyAccumulateINTEL`
name from the register types. Name each input pair after its OpenCL built-in without `intel_`, as
#815 did (`sub_group_bf16_bf16_matrix_mad_k16`, `sub_group_i8_u8_matrix_mad_k32`,
`sub_group_tf32_tf32_matrix_mad_k8`); C's type and M are overloads.
[Present wrapper](https://github.com/JuliaGPU/oneAPI.jl/blob/78fb960f28c16f731ab1500978108beddd4785b8/src/device/matrix.jl)

oneAPI.jl offers one form of `dpas` today: FP16 → FP32 at 8×16×16, on Xe-HPC, the Max 1550's
generation. The table lists every other form:

| A, B → C | M×N×K | Hardware | Do |
| --- | --- | --- | --- |
| FP16 → FP32 | 1, 2 or 4 ×16×16 | Xe-HPC | add |
| FP16 → FP16 | 1, 2, 4 or 8 ×16×16 | Xe-HPC | add |
| BF16 → FP32, BF16 → BF16 | 1, 2, 4 or 8 ×16×16 | Xe-HPC | add |
| S8, U8 → S32, four sign pairings | 1, 2, 4 or 8 ×16×32 | Xe-HPC | add |
| TF32 → FP32 | 1, 2, 4 or 8 ×16×8 | Xe-HPC from PVC-XT B0 | add |
| S4, U4 → S32, four sign pairings | 1, 2, 4 or 8 ×16×64 | Xe-HPC | datatype NA |
| FP16 → FP32 or FP16, BF16 → FP32 or BF16 | 1, 2, 4 or 8 ×16×16 | Xe2, Xe3, Xe3P | device NA (Xe2, Xe3, Xe3P) |
| S8, U8 → S32, four sign pairings | 1, 2, 4 or 8 ×16×32 | Xe2, Xe3, Xe3P | device NA (Xe2, Xe3, Xe3P) |
| TF32 → FP32 | 1, 2, 4 or 8 ×16×8 | Xe2, Xe3, Xe3P | device NA (Xe2, Xe3, Xe3P) |
| S4, U4 → S32, four sign pairings | 1, 2, 4 or 8 ×16×64 | Xe2, Xe3, Xe3P | device NA (Xe2, Xe3, Xe3P), datatype NA |
| FP16 → FP32, BF16 → FP32 | 1, 2, 4 or 8 ×8×16 | Xe-HPG, Arc A-series | device NA (Arc A-series) |
| S8, U8 → S32, four sign pairings | 1, 2, 4 or 8 ×8×32 | Xe-HPG, Arc A-series | device NA (Arc A-series) |
| S4, U4 → S32, four sign pairings | 1, 2, 4 or 8 ×8×64 | Xe-HPG, Arc A-series | device NA (Arc A-series), datatype NA |
| `dpasw` | 2, 4 or 8 ×8×K | Xe-HPG, Arc A-series | device NA (Arc A-series), SPIR-V missing |
| FP8 E4M3, E5M2 → FP32 or BF16 | 1, 2, 4 or 8 ×16×32 | Xe3P | device NA (Xe3P), datatype NA |
| FP4 → FP32 or BF16 | 1, 2, 4 or 8 ×16×64 | Xe3P, Crescent Island only | device NA (Xe3P), datatype NA |
| S2, U2 → S32, and mixed widths of 8, 4 and 2 bits | K = 32 or 64 | Xe-HPG, Xe-HPC, Xe2, Xe3 | datatype NA, SPIR-V missing for S2 and U2 |

Future work, not in this task and not in the table, because the call differs from a plain dense multiply:

- **Block-scaled `bdpas`.** FP8, FP4, FP16 or BF16 at 8×16×32, 8×16×64 and 8×16×16 on Xe3P. Each
  block of values shares one multiplier, stored apart from the values, and the instruction
  takes the multipliers of A and of B as extra arguments. Also `device NA (Xe3P)`, `datatype NA`
  and `SPIR-V missing (experimental)`.
  [Future extensions in the PR draft](draft_pr.md#future-extensions)

Notes on the table (for the agent implementing this):

- **Limits of the setup.** oneAPI.jl offers a form only on Linux, with its `ONEAPI_LTS` switch
  off, on Xe-HPC, with compute runtime build 33578 or later, in a kernel launched with
  `sub_group_size = 16`. The 32-lane layout, for M of 2, 4 or 8, needs IGC 2.19.0 or later, and
  the Max 1550's system driver has 2.11.37.
  [Conditions](https://github.com/JuliaGPU/oneAPI.jl/blob/ac2978b/src/compiler/compilation.jl)
- **TF32 needs a Max 1550 of revision B0 or later.** It qualifies if the device lists the OpenCL
  extension `cl_intel_subgroup_matrix_multiply_accumulate_tf32`, or if the low six bits of
  `oneL0.ip_version(dev)` are 5, 6 or 7. Check before adding the row.
- **A form IGC rejects is a build error.** The process exit of
  intel/intel-graphics-compiler#452 needs a module that declares an extension IGC disallows on
  the device, which no `add` row does on the Max 1550.
- **Codegen.** The SPIR-V of both emitters, as `test/device/matrix.jl` checks it, and `dpas` in
  the driver's assembly on the Max 1550. For a device that is not present, `ocloc` from NEO_jll
  compiles a SPIR-V module for a named device and prints the assembly, as IGC's own tests do:
  `ocloc compile -spirv_input -file k.spv -device pvc -options " -igc_opts 'DumpVISAASMToConsole=1'"`.
  oneAPI.jl does not call it and nobody has tried it here. Not in this task: the `device NA`
  rows stay as they are.
- **The shape query offers a row only on devices that ran it.** That is the Max 1550. It never
  offers TF32 as Float32 → Float32, which means full precision on every backend; TF32 is
  reached only by its own name (decided 2026-12-23). From
  compute runtime 26.48, Level Zero reports the supported forms itself
  (`ZE_extension_device_compute_dotproduct_ext_properties`).

## Sources

Read on 2026-12-18.
[PTX ISA 9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) ·
[LLVM 23.1.2 intrinsics](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.2/llvm/include/llvm/IR/IntrinsicsNVVM.td) ·
[LLVM 23.1.2 targets](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.2/llvm/lib/Target/NVPTX/NVPTXIntrinsics.td) ·
[CUDA.jl `wmma.jl`](https://github.com/JuliaGPU/CUDA.jl/blob/b4a8d06/CUDACore/src/device/intrinsics/wmma.jl) ·
[SPIR-V extensions](https://github.com/KhronosGroup/SPIRV-Registry/tree/737b9f2/extensions/INTEL) ·
[IGC `dpas` lowering](https://github.com/intel/intel-graphics-compiler/blob/35eacce/IGC/Compiler/Optimizer/OpenCLPasses/SpvSubgroupMMAResolution/SpvSubgroupMMAResolution.cpp) ·
[the same in the Max 1550's driver](https://github.com/intel/intel-graphics-compiler/blob/v2.11.37/IGC/Compiler/Optimizer/OpenCLPasses/SpvSubgroupMMAResolution/SpvSubgroupMMAResolution.cpp) ·
[IGC platforms](https://github.com/intel/intel-graphics-compiler/blob/35eacce/documentation/igc/supported-spirv-extensions.md) ·
[TF32 condition](https://github.com/intel/compute-runtime/blob/45906dd/shared/source/xe_hpc_core/enable_compiler_product_helper_pvc.cpp) ·
[`ocloc`](https://github.com/intel/compute-runtime/blob/45906dd/shared/offline_compiler/source/offline_compiler.cpp) ·
[oneAPI.jl shape query](https://github.com/JuliaGPU/oneAPI.jl/blob/ac2978b/src/compiler/compilation.jl)

## Report

Keep the work on a branch based as above, with a test report at its root like AMD's. Push it
to a fork only when asked. Return the revision, versions, test counts per device and what
you left out, with the reasons. In the [coverage table](draft_pr.md#instruction-coverage-of-the-backend-packages)
replace "missing" with what ran where. Delete your section of this brief when it is done.
