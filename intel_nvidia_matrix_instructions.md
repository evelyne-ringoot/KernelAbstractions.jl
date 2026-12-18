# Intel and NVIDIA matrix instructions: what exists and what is provided (2026-12-17)

Read-only inventory from sources. Nothing was compiled or run.

Legend for every cell: **C** = confirmed in a source read for this inventory, **I** = inferred (reason given), **?** = could not confirm.

## Versions inspected

| What | Revision | Date |
|---|---|---|
| KernelAbstractions.jl `er/tensorcores_intel` | `613403f` | 2026-12-17 |
| oneAPI.jl#815 head (unchanged since the Intel brief) | `78fb960` | 2026-12-16 |
| oneAPI.jl `main` | `ac1464e` | 2026-12-16 |
| CUDA.jl `main` | `ebc27c8` | 2026-12-17 |
| CUDA.jl tag `v6.6.0` / `v6.5.1` | `fdf2249` / `e8d5e84` | 2026-12-05 / 2026-11-03 |
| LLVM `main` | `58201ab` | 2026-12-18 UTC |
| LLVM `release/20.x`, `21.x`, `22.x`, `23.x` (`IntrinsicsNVVM.td` only) | branch heads | fetched 2026-12-17 |
| NVIDIA PTX ISA documentation | version 9.5 | fetched 2026-12-17 |
| intel/intel-graphics-compiler | `19ee6d6` | 2026-12-17 |
| intel/compute-runtime | `478a9ea` | 2026-12-17 |
| KhronosGroup/SPIRV-LLVM-Translator | `a219901` | 2026-12-16 |
| KhronosGroup/SPIRV-Registry | `faa5aaf` | 2026-12-16 |
| KhronosGroup/OpenCL-Docs | `588c588` | 2026-12-17 |

---

# NVIDIA

## How code reaches the hardware

- CUDA.jl (CUDACore 6.5 and later) generates PTX with an external LLVM NVPTX back end, `NVPTX_LLVM_Backend_jll` (compat `"23"` in v6.5.1/v6.6.0, `"23.1.2"` on `main`), not with Julia's in-process LLVM (20.1.8 on Julia 1.13), which only runs the middle end. **C** (`CUDACore/Project.toml`, `CUDACore/src/compatibility.jl` lines 343-350).
- So the intrinsic set that matters is LLVM 23's. LLVM 20 lacks `tcgen05.*`, `mma.sp`, FP8 `mma` and block scaling; LLVM 22 and 23 have them. **C** (`IntrinsicsNVVM.td` on each release branch).
- Correction to the task brief: LLVM **does** have `mma.sync` intrinsics, `llvm.nvvm.mma.*` (class `MMA_NAME`, list `NVVM_MMA_OPS.all_mma_ops`), present since at least LLVM 15. **C**. KA's CUDA adapter calls them directly.
- LLVM has **no** `wgmma.mma_async` intrinsic: only `llvm.nvvm.wgmma.fence.sync.aligned`, `.commit_group.sync.aligned`, `.wait_group.sync.aligned`. **C** (LLVM main and 20-23). `wgmma.mma_async` is reachable only as inline PTX.
- `tcgen05.mma` intrinsics exist from LLVM 22 (`llvm.nvvm.tcgen05.mma[.sp].{shared,tensor}[.scale_d][.ashift]`, `.disable_output_lane`, `.block_scale`, `.ws`, `.decompress`). **C**. KA issues `tcgen05.mma` as inline PTX instead and uses the `llvm.nvvm.tcgen05.ld/st/commit` intrinsics.
- An intrinsic that Julia's LLVM 20 does not know still reaches the LLVM 23 back end. **I**: KA calls `llvm.nvvm.tcgen05.ld.*` (absent from LLVM 20) on Julia 1.13.3 and the draft reports it running on B200.

## Table N1. Warp-level `wmma.*` (load / mma / store; opaque fragments)

Hardware column: minimum `sm_` from the PTX ISA 9.5 "Target ISA Notes" of `wmma.mma`. Every later generation (Turing sm_75, Ampere sm_80/86, Ada sm_89, Hopper sm_90, Blackwell sm_100/sm_120) keeps the form. **C** for the minimum level; "every later generation keeps it" is **I** (PTX says "sm_XX or higher").

| A, B -> C/D | Shape M×N×K | Variants | Hardware (min) | LLVM intrinsic | CUDA.jl `main` `ebc27c8` | CUDA.jl `v6.6.0` | KA adapter |
|---|---|---|---|---|---|---|---|
| FP16 -> FP16 or FP32 (C and D independently) | 16×16×16 | row/col A, B | sm_70 Volta **C** | `llvm.nvvm.wmma.m16n16k16.mma.{row,col}.{row,col}.{f16,f32}.{f16,f32}` **C** | **yes**, `WMMA.mma`, `llvm_wmma_mma_*` **C** | yes **C** | no (uses `mma`) **C** |
| FP16 -> FP16 or FP32 | 32×8×16, 8×32×16 | row/col | sm_70, PTX 6.1 **C** | same, `m32n8k16`, `m8n32k16` **C** | **yes** **C** | yes **C** | no **C** |
| FP16 | all three | `.satfinite` | removed in PTX 6.5 **C** | still defined (`satfinite` allowed for `f16` in `NVVM_WMMA_SUPPORTED`) **C** | no **C** | no **C** | no |
| S8 or U8 (both the same) -> S32 | 16×16×16, 32×8×16, 8×32×16 | row/col | sm_72 **C** (Xavier; first desktop/server part is sm_75 **I**) | `...mma.{row,col}.{row,col}.{s8,u8}` **C** | **yes** **C** | yes **C** | no **C** |
| S8/U8 -> S32 | same | `.satfinite` | sm_72 **C** | `...{s8,u8}.satfinite` **C** | **no** **C** | no **C** | no |
| BF16 -> FP32 | 16×16×16, 32×8×16, 8×32×16 | row/col | sm_80 Ampere **C** | `...mma.{row,col}.{row,col}.bf16` **C** | **yes** **C** | yes **C** (32×8×16 and 8×32×16 "failed at run time" before `main`, per NEWS.md **C**) | no **C** |
| TF32 -> FP32 | 16×16×8 | row/col | sm_80 **C** | `llvm.nvvm.wmma.m16n16k8.mma.{row,col}.{row,col}.tf32` **C** | **yes** (#3679) **C** | **no** **C** | no **C** |
| FP64 -> FP64 | 8×8×4 | row/col; `.rn/.rz/.rm/.rp` | sm_80 **C** | `llvm.nvvm.wmma.m8n8k4.mma.{row,col}.{row,col}[.rn|.rz|.rm|.rp].f64` **C** | **yes**, with rounding mode **C** | **no** **C** | no **C** |
| S4 or U4 (both the same) -> S32 | 8×8×32 | row.col only; `.satfinite` | sm_75 Turing **C** | `llvm.nvvm.wmma.m8n8k32.mma.row.col.{s4,u4}[.satfinite]` **C** | **no** **C** | no **C** | no **C** |
| B1 -> S32 (`xor.popc`, `and.popc`) | 8×8×128 | row.col only | sm_75; `.and` needs sm_80 **C** | `llvm.nvvm.wmma.m8n8k128.mma.{xor,and}.popc.row.col.b1` **C** | **no** **C** | no **C** | no **C** |

`wmma.load.{a,b,c}` / `wmma.store.d` exist for each fragment above with and without `.stride`. **C**. CUDA.jl wraps the `.stride` forms only, in the generic, `shared` and `global` address spaces. **C**.

## Table N2. Warp-level `mma.sync` (explicit register fragments), dense

There is no `wmma` form of any row in this table: these shapes exist only as `mma`. Hardware column from the PTX ISA 9.5 `mma` "Target ISA Notes". **C**.

| A, B -> C/D | Shape M×N×K | Variants | Hardware (min) | LLVM intrinsic (`llvm.nvvm.mma.<geom>.row.col...`) | LLVM release | CUDA.jl (`main` and `v6.6.0`) | KA adapter `613403f` |
|---|---|---|---|---|---|---|---|
| FP16 -> FP16 or FP32 | 8×8×4 (four products per warp) | row/col A, B; C=FP16 with D=FP32 allowed, not the reverse | sm_70 Volta ("optimized for sm_70") **C** | `mma.m8n8k4.{row,col}.{row,col}.{f16.f16,f32.f16,f32.f32}` **C** | 15+ **C** | no **C** | **yes**, as (32,8,4), FP16->FP32 and FP16->FP16, `row.col` **C** |
| FP16 -> FP16 or FP32 (C = D) | 16×8×8 | row.col | sm_75 Turing **C** | `mma.m16n8k8.row.col.{f16.f16,f32.f32}` **C** | 15+ **C** | no **C** | **yes** **C** |
| FP16 -> FP16 or FP32 (C = D) | 16×8×16 | row.col | sm_80 Ampere **C** | `mma.m16n8k16.row.col.{f16.f16,f32.f32}` **C** | 15+ **C** | no **C** | **yes** **C** |
| BF16 -> FP32 | 16×8×8, 16×8×16 | row.col | sm_80 **C** | `mma.m16n8k{8,16}.row.col.bf16` **C** | 15+ **C** | no **C** | **yes** (both) **C** |
| TF32 -> FP32 | 16×8×4, 16×8×8 | row.col | sm_80 **C** | `mma.m16n8k{4,8}.row.col.tf32` **C** | 15+ **C** | no **C** | **no** (Float32 inputs take KA's software path "to retain full precision") **C** |
| FP64 -> FP64 | 8×8×4 | row.col | sm_80 **C** | `mma.m8n8k4.row.col.f64` **C** | 15+ **C** | no **C** | **yes** **C** |
| FP64 -> FP64 | 16×8×4, 16×8×8, 16×8×16 | row.col | sm_90 Hopper, PTX 7.8 **C** | `mma.m16n8k{4,8,16}.row.col.f64` **C** | 22+ **C** (absent in 20, 21) | no **C** | **no** **C** |
| S8/U8 (A and B may differ) -> S32 | 8×8×16 | row.col; `.satfinite` | sm_75 **C** | `mma.m8n8k16.row.col[.satfinite].{s8,u8,s8.u8,u8.s8}` **C** | 15+ **C** | no **C** | **yes** for S8×S8 and U8×U8, wrapping **C**; mixed sign and `.satfinite` **no** **C** |
| S8/U8 -> S32 | 16×8×16, 16×8×32 | row.col; `.satfinite` | sm_80 **C** | `mma.m16n8k{16,32}.row.col[.satfinite].{s8,u8,s8.u8,u8.s8}` **C** | 15+ **C** | no **C** | **yes** same-sign, wrapping **C** |
| S4/U4 (may differ) -> S32 | 8×8×32 | row.col; `.satfinite` | sm_75 **C** | `mma.m8n8k32.row.col[.satfinite].{s4,u4,s4.u4,u4.s4}` **C** | 15+ **C** | no **C** | **no** **C** |
| S4/U4 -> S32 | 16×8×32, 16×8×64 | row.col; `.satfinite` | sm_80 **C** | `mma.m16n8k{32,64}.row.col[.satfinite].{s4,...}` **C** | 15+ **C** | no **C** | **no** **C** |
| B1 -> S32 (`xor.popc`, `and.popc`) | 8×8×128 | row.col | sm_75 (PTX) **C**; LLVM's predicate asks sm_80 **C** | `mma.{xor,and}.popc.m8n8k128.row.col.b1` **C** | 15+ **C** | no **C** | **no** **C** |
| B1 -> S32 | 16×8×128, 16×8×256 | row.col | sm_80 **C** | `mma.{xor,and}.popc.m16n8k{128,256}.row.col.b1` **C** | 15+ **C** | no **C** | **no** **C** |
| FP8 E4M3/E5M2 (any pairing) -> FP32 | 16×8×32 | row.col | sm_89 Ada, PTX 8.4 **C** | `mma.m16n8k32.row.col.f32.{e4m3,e5m2}.{e4m3,e5m2}.f32` **C** | 22+ **C** | no **C** | **no** **C** |
| FP8 E4M3/E5M2 -> FP16 or FP32 (C = D) | 16×8×16; and FP16 accumulators at 16×8×32 | row.col | sm_89 with PTX 8.7 per `mma` notes **C**; the `mma.sp` notes say the FP16-accumulator forms need sm_120 **C** (not reconciled **?**) | `mma.m16n8k16.row.col.{f16,f32}.{e4m3,e5m2}.{e4m3,e5m2}.{f16,f32}` **C** | 22+ **C** | no **C** | **no** **C** |
| FP6 E3M2/E2M3, FP4 E2M1 (and mixes with FP8) -> FP16 or FP32 | 16×8×32 | `.kind::f8f6f4` | sm_120a; sm_120f from PTX 8.8 (RTX 50 / RTX PRO Blackwell) **C** | `mma.m16n8k32.row.col.kind.f8f6f4.<d>.<a>.<b>.<c>` **C** | 22+ **C** | no **C** | **no** **C** |
| MX FP8/FP6/FP4 × UE8M0 scale -> FP32 | 16×8×32 | `.kind::mxf8f6f4.block_scale.scale_vec::1X` | sm_120a / sm_120f **C** | `llvm.nvvm.mma.block.scale.m16n8k32.row.col.mxf8f6f4[.scale.1x].f32.<a>.<b>.f32.ue8m0` **C** | 22+ **C** | no **C** | **no** **C** |
| MX FP4 (E2M1) × UE8M0 or UE4M3 scale -> FP32 | 16×8×64 | `.kind::mxf4` (2X), `.kind::mxf4nvf4` (2X, 4X) | sm_120a / sm_120f; 4X with UE8M0 needs PTX 9.1 **C** | `llvm.nvvm.mma.block.scale.m16n8k64.row.col.{mxf4,mxf4nvf4}[.scale.2x|.scale.4x].f32.e2m1.e2m1.f32.{ue8m0,ue4m3}` **C** | 22+ **C** | no **C** | **no** **C** |

`ldmatrix` (sm_75), `stmatrix` (sm_90), `movmatrix` and the Blackwell 8-bit `ldmatrix`/`stmatrix` forms have LLVM intrinsics **C**; neither CUDA.jl nor KA uses them **C**.

## Table N3. Sparse `mma.sp` / `mma.sp::ordered_metadata` (2:4 structured-sparse A; `mma` only)

All need sm_80 or higher; `.sp::ordered_metadata` from PTX 8.5. **C**. LLVM: `llvm.nvvm.mma.{sp,sp.ordered.metadata}.<geom>.row.col...` (block scale: `llvm.nvvm.mma.sp.ordered.metadata.block.scale...`), LLVM 22+ **C**. CUDA.jl: none **C**. KA: none **C**.

| A, B -> C/D | Shape M×N×K | Hardware (min) |
|---|---|---|
| FP16 -> FP16 or FP32 | 16×8×16, 16×8×32 | sm_80 **C** |
| BF16 -> FP32 | 16×8×16, 16×8×32 | sm_80 **C** |
| TF32 -> FP32 | 16×8×8, 16×8×16 | sm_80 **C** |
| S8/U8 -> S32 (`.satfinite` optional) | 16×8×32, 16×8×64 | sm_80 **C** |
| S4/U4 -> S32 (`.satfinite` optional) | 16×8×64, 16×8×128 | sm_80 **C** |
| FP8 E4M3/E5M2 -> FP32 | 16×8×64 | sm_89 **C** |
| FP8/FP6/FP4 `.kind::f8f6f4` -> FP16 or FP32 | 16×8×64 | sm_120a / sm_120f **C** |
| MX FP8/FP6/FP4 block scale -> FP32 | 16×8×64 | sm_120a / sm_120f **C** |
| MX FP4 block scale (`mxf4`, `mxf4nvf4`) -> FP32 | 16×8×128 | sm_120a, sm_121a **C** |

## Table N4. Beyond the warp: Hopper `wgmma` and Blackwell `tcgen05`

| Instruction | A, B -> D | Shape | Hardware | LLVM | CUDA.jl | KA adapter |
|---|---|---|---|---|---|---|
| `wgmma.mma_async` | FP16 -> FP16/FP32; BF16 -> FP32 | 64×N×16, N = 8..256 step 8 | sm_90a only **C** | no intrinsic (only fence / commit_group / wait_group) **C** | no **C** | no ("Future extensions: Hopper") **C** |
| `wgmma.mma_async` | TF32 -> FP32 | 64×N×8 | sm_90a **C** | none **C** | no | no |
| `wgmma.mma_async` | FP8 E4M3/E5M2 -> FP16/FP32 | 64×N×32 | sm_90a **C** | none **C** | no | no |
| `wgmma.mma_async` | S8/U8 -> S32 (`.satfinite`) | 64×N×32, N in 8,16,24,32,48,...,224 | sm_90a **C** | none **C** | no | no |
| `wgmma.mma_async` | B1 -> S32 (`and.popc`) | 64×N×256 | sm_90a **C** | none **C** | no | no |
| `wgmma.mma_async.sp` | sparse A forms | 64×N×{16,32,64} | sm_90a **I** (section read only for its headings) | none **C** | no | no |
| `tcgen05.mma` `.kind::f16` | FP16 or BF16 -> FP32 (D in tensor memory) | M = 64 or 128 (256 with `cta_group::2`), N up to 256, K = 16 per issue: shape fields **I** from KA's descriptor code, not re-read in PTX | sm_100a, sm_110a (was sm_101a); sm_100f / sm_110f families from PTX 8.8 **C** | `llvm.nvvm.tcgen05.mma[.sp].{shared,tensor}*`, LLVM 22+ **C** | no **C** | **yes** for FP16 -> FP32, M in {64,128}, via inline PTX on `sm_100a`/`sm_100f` **C** |
| `tcgen05.mma` `.kind::tf32`, `.kind::f8f6f4` | TF32; FP8/FP6/FP4 -> FP32 | same M, N | same **C** | same intrinsic, `kind` immediate **C** | no | no **C** |
| `tcgen05.mma` `.kind::i8` | S8/U8 -> S32 | same | sm_100a, sm_110a only (not the `f` families) **C** | same; predicate `hasTcgen05MMAI8Kind` **C** | no | no **C** |
| `tcgen05.mma ... .block_scale` | MX FP8/FP6/FP4, MX FP4, NVFP4 -> FP32 | same | sm_100a / sm_110a (+ `f` families) **C** | `llvm.nvvm.tcgen05.mma.*.block_scale*` **C** | no | no **C** |
| `tcgen05.mma.sp`, `.ws`, `.ws.sp`, decompress | sparse A, weight-stationary, compressed B | same | Blackwell; some forms sm_107a (LLVM "Rubin family" predicates) **C** for LLVM, PTX notes not read in full **?** | intrinsics exist **C** | no | no **C** |

## NVIDIA: missing from CUDA.jl

Reachable through the compiler CUDA.jl already uses (LLVM 23 NVPTX back end), not wrapped by `WMMA` on `main` `ebc27c8`:

1. `wmma` S4/U4 -> S32 at 8×8×32 (sm_75).
2. `wmma` B1 -> S32 at 8×8×128 with `xor.popc` / `and.popc` (sm_75 / sm_80).
3. `.satfinite` on integer `wmma.mma` (S8/U8).
4. The whole `mma.sync` family (Table N2): no `llvm.nvvm.mma.*` wrapper exists in CUDA.jl at all. This includes the only FP16 form for Turing-sized fragments (16×8×8), 16×8×16, BF16 16×8×{8,16}, TF32 16×8×{4,8}, FP64 on Hopper 16×8×{4,8,16}, mixed-sign 8-bit, 4-bit, 1-bit, FP8 (sm_89), FP6/FP4 and block scaling (sm_120a/f).
5. Sparse `mma.sp` (Table N3).
6. `ldmatrix` / `stmatrix` / `movmatrix`.
7. `tcgen05.mma` and its helpers (alloc, ld, st, commit, fence, wait), Blackwell sm_100a/f.

Additionally missing from the released `v6.6.0` tag but present on `main`: TF32 `wmma` 16×16×8 and FP64 `wmma` 8×8×4. In `v6.6.0` the high-level `WMMA.Config` API maps only `Float16` and `BFloat16` inputs; S8/U8 are there as low-level `llvm_wmma_*` calls only. **C**

Not reachable from Julia through an intrinsic at all:

- `wgmma.mma_async` and `wgmma.mma_async.sp` (Hopper sm_90a): LLVM has no intrinsic. Only inline PTX (`@asmcall`) can emit them, and they need four-warp participation, shared-memory descriptors and `wgmma.commit_group`/`wait_group`.

What KA registers without CUDA.jl's help (it calls the LLVM intrinsics itself): FP16 -> FP32 and FP16 -> FP16 at 8×8×4 ×4, 16×8×8, 16×8×16; BF16 -> FP32 at 16×8×8, 16×8×16; FP64 at 8×8×4; S8 and U8 -> S32 at 8×8×16, 16×8×16, 16×8×32; `tcgen05.mma.kind::f16` FP16 -> FP32. KA does not use `WMMA` at all.

---

# Intel

## How code reaches the hardware

- The hardware instruction is `dpas` (Dot Product Accumulate Systolic): `D = C + A×B` with `M` = repeat count (1..8), `N` = execution size (8 before Xe-HPC, 16 from Xe-HPC on), `K` = systolic depth × operations per 32-bit channel. Only depth 8 is supported from Xe-HP on, so K = 8 (TF32), 16 (FP16, BF16), 32 (8-bit, FP8), 64 (4-bit, 2-bit, FP4). **C** (IGC `documentation/visa/instructions/DPAS.md`).
- `dpasw` ("wide") shares A between two fused EUs. It exists only on Xe-HP / Xe-HPG (DG2). "PVC does not have DPASW". **C** (`DPASW.md`; IGA models `ModelXeHP.hpp`, `ModelXeHPG.hpp` have `Op::DPASW`, `ModelXeHPC/Xe2/Xe3/Xe3pXPC.hpp` do not; IGC `supportDpaswInstruction() = hasFusedEU() && supportDpasInstruction()`).
- `bdpas` (block-scaled) exists only in the Xe3P model. **C** (`ModelXe3pXPC.hpp`, IGC `isCoreChildOf(IGFX_XE3P_CORE)`).
- From SPIR-V there is one instruction, `OpSubgroupMatrixMultiplyAccumulateINTEL` (extension `SPV_INTEL_subgroup_matrix_multiply_accumulate`, revision 1, 2025-01-07). M = components of the result type, N = sub-group size, K = a constant operand, element types by "Matrix Multiply Accumulate Operands" flags. **C**.
- oneAPI.jl#815 emits it by calling `__spirv_SubgroupMatrixMultiplyAccumulateINTEL` (Itanium-mangled). On the default driver path oneAPI.jl uses the LLVM SPIR-V back end (`SPIRV_LLVM_Backend_jll` compat `"23"`); with `ONEAPI_LTS` it uses the Khronos translator and never adds the matrix extension. **C** (`src/device/matrix.jl`, `src/compiler/compilation.jl` lines 331-346, `Project.toml`).
- LLVM's SPIR-V back end knows the instruction and flags 0x1 to 0x2000 from LLVM 21 on (absent in 19, 20). It does not define the FP8 (0x4000-0x20000) or FP4 (0x40000, 0x80000) flags, nor the scaled instruction, on `main`. **C**. The Khronos translator `a219901` has base, `_float4`, `_float8` and an internal `SubgroupScaledMatrixMultiplyAccumulateINTEL`. **C**.
- IGC lowers the instruction in `SpvSubgroupMMAResolution.cpp` against a table per execution width. IGC accepts the extension on "XE_HPG+ except METEORLAKE, ARL H, ARL S, ARL U (DG2, PVC, BMG, LUNARLAKE, PTL, NVL S, NVL P, CRI)". **C** (`documentation/igc/supported-spirv-extensions.md`, `SPIRVExtensions.td`).
- Level Zero does not report shapes; the compute runtime only advertises the OpenCL extension strings. **C** (no match in `level_zero/core/source`; oneAPI.jl comment says the same).

## Table I1. `dpas` forms reachable through `OpSubgroupMatrixMultiplyAccumulateINTEL`

N = 8 on Xe-HPG (DG2: Arc A-series, Flex); N = 16 on Xe-HPC (PVC: Max 1100/1550), Xe2 (LNL, BMG), Xe3 (PTL, WCL, NVL-S/U) and Xe3P (NVL-P, CRI). M is 1, 2, 4 or 8 in every row (IGC rejects other M). **C** for the IGC/NEO platform lists and for N (`hasExecSize16DPAS() = isCoreChildOf(IGFX_XE_HPC_CORE)`); the marketing names per code name are **I** (only "DG2 aka ACM/Alchemist" is in the source).

| A, B -> C | Shape M×N×K | Hardware | SPIR-V operand flags | IGC accepts (2.11.37 = Max 1550 system driver; `main`) | oneAPI.jl#815 `78fb960` | KA adapter `613403f` |
|---|---|---|---|---|---|---|
| FP16 -> FP32 | {1,2,4,8}×16×16 | Xe-HPC, Xe2, Xe3, Xe3P **C** | `MatrixAPackedFloat16INTEL \| MatrixBPackedFloat16INTEL` (0xC00) **C** | yes, both **C** | **yes for M = 8 on Xe-HPC only**: `oneAPI.sub_group_f16_f16_matrix_mad_k16`, `src/device/matrix.jl` **C**; M = 1, 2, 4 no **C**; Xe2/Xe3 no (shape query requires IP 12.60) **C** | **yes**, 8×16×16 (a 32-lane unit is two sub-groups) **C** |
| FP16 -> FP32 | {1,2,4,8}×8×16 | Xe-HPG (DG2) **C** | same **C** | yes (SIMD8 table) **C** | no ("Arc ... only supports the SIMD8 form. Restrict this form to Xe-HPC") **C** | no **C** |
| FP16 -> FP16 | {1,2,4,8}×16×16 | Xe-HPC and later **C** (IGC table); Xe-HPG has it in the encoder model but not in IGC's SIMD8 table **C** | same flags, result type `half` **C** | yes at N = 16 **C** | no **C** | no **C** |
| BF16 -> FP32 | {1,2,4,8}×N×16, N = 8 or 16 | Xe-HPG, Xe-HPC, Xe2, Xe3, Xe3P **C** | `MatrixAPackedBFloat16INTEL \| MatrixBPackedBFloat16INTEL` (0x3000) **C** | yes **C** | no **C** | no **C** |
| BF16 -> BF16 | {1,2,4,8}×16×16 | Xe-HPC and later **C** | + `MatrixCBFloat16INTEL \| MatrixResultBFloat16INTEL` **C** | yes at N = 16 **C** | no **C** | no **C** |
| S8/U8 (four sign pairings) -> S32 | {1,2,4,8}×N×32 | all DPAS platforms **C** | `MatrixAPackedInt8INTEL \| MatrixBPackedInt8INTEL` + `Matrix{A,B}SignedComponentsINTEL` **C** | yes **C** | no (`subgroup_matrix_shapes(dev, Int8, Int32) == ()` in its tests) **C** | no **C** |
| S4/U4 (four sign pairings) -> S32 | {1,2,4,8}×N×64 | all DPAS platforms **C** | `MatrixAPackedInt4INTEL \| MatrixBPackedInt4INTEL` + sign flags **C** | yes **C** | no **C** | no **C** |
| TF32 -> FP32 | {1,2,4,8}×16×8 | PVC-XT B0 and later non-VG steppings; all Xe2, Xe3, Xe3P; not Xe-HPG **C** (compute-runtime `isMatrixMultiplyAccumulateTF32Supported`); that a given Max 1550 is such a stepping **I** | `MatrixATF32INTEL \| MatrixBTF32INTEL` (0x300) **C** | yes at N = 16 **C** | no **C** | no **C** |
| Any row above at sub-group size 32 ("32n16": even rows on lanes 0-15, odd rows on 16-31) | M×16×K | Xe-HPC and later **C** | same **C** | `main` and 2.41.16 yes, 2.11.37 no **C** | no (requires `sub_group_size=16`) **C** | no (KA passes `sub_group_size = 16`) **C** |

## Table I2. `dpas` family forms not reachable through the published SPIR-V instruction on oneAPI.jl's compiler path

| Instruction | A, B -> C | Shape | Hardware | Compiler exposure | oneAPI.jl | KA |
|---|---|---|---|---|---|---|
| `dpas` FP8 (E4M3 "hf8", E5M2 "bf8", four pairings) | -> FP32 or BF16 | {1,2,4,8}×16×32 | Xe3P: NVL-P, CRI **C** (IGC `hasFP8Dpas`). The Xe-HPC encoder model also lists `F <- F,BF8,HF8`; hardware support there **?** | `SPV_INTEL_subgroup_matrix_multiply_accumulate_float8` (rev. 2, 2026-11-20), flags 0x4000-0x20000 **C**; Khronos translator yes **C**; LLVM SPIR-V back end: flags not defined **C**; IGC: "experimentally supported" **C** | no **C** | no **C** |
| `dpas` FP4 (E2M1) | -> FP32 or BF16 | {1,2,4,8}×16×64 | Xe3P except NVL: CRI **C** | `..._float4` (rev. 2), flags 0x40000, 0x80000 **C**; translator yes, LLVM back end no, IGC experimental **C** | no | no |
| `bdpas` (block scaled, E8M0 scales) | FP16, BF16 (K=16); FP8 (K=32); FP4 (K=64) -> FP32, FP16 or BF16 | 8×16×K | Xe3P **C** | `__spirv_SubgroupScaledMatrixMultiplyAccumulateINTEL`: IGC lowers it **C**; translator has it as an internal opcode under `SPV_INTEL_subgroup_scaled_matrix_multiply_accumulate` **C**; no such extension file in SPIRV-Registry `faa5aaf` **C**; LLVM back end no **C** | no | no |
| `dpas` 2-bit integers and mixed integer precisions (8×4, 8×2, 4×2, ...) | S2/U2/S4/U4/S8/U8 -> S32 | {1,2,4,8}×N×{32,64} | all DPAS platforms: encoder models list `UB,B,U4,S4,U2,S2` **C** | OpenCL C built-ins in IGC's BiF only (`intel_sub_group_{i,u}{8,4,2}_{i,u}{8,4,2}_matrix_mad_k{32,64}`) **C**; not in the published OpenCL extension **C**; no SPIR-V flag for 2-bit **C**; IGC's SPIR-V tables require A and B both 8-bit or both 4-bit **C** | no | no |
| `dpasw` (split / wide) | S8/U8, S4/U4, S2/U2 -> S32; FP16, BF16 -> FP32 | {2,4,8}×8×K | Xe-HPG (DG2) only **C** | OpenCL C built-ins `intel_sub_group_*_split_matrix_mad_k*` under `cl_intel_subgroup_split_matrix_multiply_accumulate`, advertised by the compute runtime for Xe-HPG only **C**; no SPIR-V instruction **C** | no | no |
| `dpas` with M = 3, 5, 6, 7 | any | M×N×K | repeat count is a free field in the instruction **C** | IGC: "M dimension must be 1, 2, 4 or 8" **C** | no | no |
| `dpas` DF (double) | FP64 | not documented | listed only as an operand type in `DPAS.md` **C**; no platform model has it **C**; existence **?** | none **C** | no | no |

A second compiler path to `dpas` exists: `SPV_KHR_cooperative_matrix` / `SPV_INTEL_joint_matrix` (IGC `JointMatrixFuncsResolutionPass`, "experimental", Xe-HPG+ except MTL and ARL-S; LLVM's SPIR-V back end lists both extensions). **C**. oneAPI.jl does not use it **C**; the KA draft lists it under future OpenCL work.

## Intel: which GPUs have what

| Core (code names) | `dpas` | N | `dpasw` | TF32 | FP8 / FP4 / `bdpas` | SPIR-V ext accepted by IGC | oneAPI.jl#815 offers a shape |
|---|---|---|---|---|---|---|---|
| Gen12LP (TGL, ADL, DG1) | no **C** | - | no | no | no | no **C** | no |
| Xe-HPG (DG2) | yes **C** | 8 **C** | yes **C** | no **C** | no **C** | yes **C** | no **C** |
| Xe-HPC (PVC; PVC-VG excluded) | yes **C** | 16 **C** | no **C** | XT B0+ **C** | no in IGC **C** | yes **C** | **yes, (8,16,16) FP16 -> FP32**, Linux, NEO build >= 33578, not LTS **C** |
| Xe-LPG (MTL) | no **C** | - | no | no | no | no **C** | no |
| Xe-LPG+ (ARL) | ARL-H advertised by the runtime, ARL-S excluded in IGC **C** | **?** | no **I** | **?** | no | no (`Not<ExactPlatform<IGFX_ARROWLAKE>>`) **C** | no |
| Xe2 (LNL, BMG) | yes **C** | 16 **C** | no **C** | yes **C** | no **C** | yes **C** | no (IP check) **C** |
| Xe3 (PTL, WCL, NVL-S/U) | yes **C** | 16 **C** | no **C** | yes **C** | no **C** | yes (PTL, NVL-S listed) **C** | no **C** |
| Xe3P (NVL-P, CRI) | yes **C** | 16 **C** | no **C** | yes **C** | FP8 yes; FP4 and float4 ext on CRI only; `bdpas` yes **C** | yes **C** | no **C** |

No Intel GPU other than one Max 1550 has run any of this (KA draft). Everything in the hardware columns is from compiler, runtime and specification sources, not from execution.

## Intel: missing from oneAPI.jl#815

Reachable through the compiler path oneAPI.jl already uses (LLVM SPIR-V back end 23 + IGC), not wrapped:

1. FP16 -> FP32 with M = 1, 2, 4 (same instruction, shorter vectors).
2. FP16 -> FP16 accumulators.
3. BF16 -> FP32 and BF16 -> BF16.
4. S8/U8 -> S32 at K = 32, four sign pairings.
5. S4/U4 -> S32 at K = 64, four sign pairings.
6. TF32 -> FP32 at K = 8.
7. Every N = 8 form on Xe-HPG (Arc A-series): FP16, BF16 -> FP32; 8-bit; 4-bit. The shape query returns `()` there.
8. Every N = 16 form on Xe2 / Xe3 / Xe3P (Lunar Lake, Battlemage, Panther Lake, ...): IGC lists the extension as supported, oneAPI.jl restricts to IP 12.60.
9. The sub-group-size-32 layout.
10. Windows, and the LTS driver: `subgroup_matrix_shapes` returns `()`.

Not reachable from Julia today, and why:

- FP8 and FP4 `dpas`: flags missing from the LLVM SPIR-V back end; hardware is Xe3P only; IGC support is experimental.
- `bdpas`: no published SPIR-V extension; LLVM back end has nothing.
- `dpasw`: no SPIR-V instruction at all, only OpenCL C built-ins; DG2 only.
- 2-bit and mixed-precision integer `dpas`: no SPIR-V flag (2-bit) or rejected by IGC's tables (mixed).
- Whether a SPIR-V module from Julia could import IGC's OpenCL C built-ins by mangled name (which would reach the last two) was not checked. **?**

---

# What could not be confirmed

- NVIDIA: nothing was assembled or run. "Reachable" means the LLVM `.td` on the release branch CUDA.jl's back end is versioned after defines the intrinsic and its predicate; `NVPTX_LLVM_Backend_jll` itself was not unpacked.
- NVIDIA: PTX's `mma` notes give sm_89 for FP8 at 16×8×16 and for FP16 accumulators; the `mma.sp` notes give sm_120 for the FP16-accumulator forms. Not reconciled.
- NVIDIA: `tcgen05.mma` shape limits (M, N, K per kind) and the sparse `wgmma` notes were not read in full.
- NVIDIA: LLVM requires sm_80 for `mma.m8n8k128` B1 where PTX says sm_75.
- Intel: no public Xe ISA reference was found outside IGC's vISA documentation and IGA models; those are the "hardware" source here.
- Intel: product names for code names (Max 1100 = PVC, Arc B-series = BMG, ...) are from general knowledge.
- Intel: ARL-H execution size and TF32; FP8 on Xe-HPC (encoder model only); DF `dpas`.
- Intel: IGC versions other than 2.11.37, 2.41.16 and `main` were not inspected; the IGC paired with NEO 26.35.39758 (oneAPI.jl's pinned `NEO_jll`) was not identified.

# Sources

- LLVM NVVM intrinsics: https://github.com/llvm/llvm-project/blob/58201ab3472064522711d4bfe7a23ddd8fe4c79a/llvm/include/llvm/IR/IntrinsicsNVVM.td
- LLVM NVPTX instruction predicates: https://github.com/llvm/llvm-project/blob/58201ab3472064522711d4bfe7a23ddd8fe4c79a/llvm/lib/Target/NVPTX/NVPTXIntrinsics.td and `NVPTXInstrInfo.td` in the same directory
- LLVM release branches: https://github.com/llvm/llvm-project/blob/release/20.x/llvm/include/llvm/IR/IntrinsicsNVVM.td (also `release/21.x`, `22.x`, `23.x`)
- LLVM SPIR-V back end: https://github.com/llvm/llvm-project/blob/58201ab3472064522711d4bfe7a23ddd8fe4c79a/llvm/lib/Target/SPIRV/SPIRVSymbolicOperands.td , `SPIRVBuiltins.td`, `SPIRVInstrInfo.td`
- Julia's LLVM version: https://github.com/JuliaLang/julia/blob/release-1.13/deps/llvm.version
- PTX ISA 9.5: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (sections 9.7.16, 9.7.17, 9.7.18)
- CUDA.jl WMMA: https://github.com/JuliaGPU/CUDA.jl/blob/ebc27c81e38fdc0e767b5e62ae034efefdaa8e53/CUDACore/src/device/intrinsics/wmma.jl ; v6.6.0: https://github.com/JuliaGPU/CUDA.jl/blob/v6.6.0/CUDACore/src/device/intrinsics/wmma.jl
- CUDA.jl back end: https://github.com/JuliaGPU/CUDA.jl/blob/ebc27c81e38fdc0e767b5e62ae034efefdaa8e53/CUDACore/Project.toml , `CUDACore/src/compatibility.jl`
- oneAPI.jl#815: https://github.com/JuliaGPU/oneAPI.jl/pull/815 ; files at `78fb960`: https://github.com/JuliaGPU/oneAPI.jl/blob/78fb960f28c16f731ab1500978108beddd4785b8/src/device/matrix.jl , `src/compiler/compilation.jl`
- SPIR-V extension: https://github.khronos.org/SPIRV-Registry/extensions/INTEL/SPV_INTEL_subgroup_matrix_multiply_accumulate.html ; sources https://github.com/KhronosGroup/SPIRV-Registry/tree/faa5aaf/extensions/INTEL (`..._accumulate.adoc`, `..._float4.adoc`, `..._float8.adoc`)
- OpenCL extensions: https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroup_matrix_multiply_accumulate.html ; sources https://github.com/KhronosGroup/OpenCL-Docs/tree/588c588/extensions (`cl_intel_subgroup_matrix_multiply_accumulate.adoc`, `..._tf32.adoc`, `cl_intel_subgroup_split_matrix_multiply_accumulate.adoc`)
- SPIRV-LLVM-Translator: https://github.com/KhronosGroup/SPIRV-LLVM-Translator/blob/a219901/lib/SPIRV/libSPIRV/SPIRVInstruction.h , `include/LLVMSPIRVExtensions.inc`
- IGC lowering: https://github.com/intel/intel-graphics-compiler/blob/19ee6d6/IGC/Compiler/Optimizer/OpenCLPasses/SpvSubgroupMMAResolution/SpvSubgroupMMAResolution.cpp ; at the Max 1550 system driver: https://github.com/intel/intel-graphics-compiler/blob/v2.11.37/IGC/Compiler/Optimizer/OpenCLPasses/SpvSubgroupMMAResolution/SpvSubgroupMMAResolution.cpp
- IGC platform gating: https://github.com/intel/intel-graphics-compiler/blob/19ee6d6/IGC/AdaptorOCL/ocl_igc_interface/extensions/SPIRVExtensions.td , `documentation/igc/supported-spirv-extensions.md`, `IGC/Compiler/CISACodeGen/Platform.hpp`
- IGC OpenCL built-ins: https://github.com/intel/intel-graphics-compiler/blob/19ee6d6/IGC/BiFModule/Languages/OpenCL/IBiF_dpas.cl
- vISA instruction documentation: https://github.com/intel/intel-graphics-compiler/blob/19ee6d6/documentation/visa/instructions/DPAS.md , `DPASW.md`
- IGA per-platform encoder models: https://github.com/intel/intel-graphics-compiler/tree/19ee6d6/visa/iga/IGALibrary/Models/bxml
- compute-runtime extension strings and caps: https://github.com/intel/compute-runtime/blob/478a9ea/shared/source/helpers/compiler_product_helper.cpp , `shared/source/release_helpers/caps/`, `shared/source/xe_hpc_core/enable_compiler_product_helper_pvc.cpp`
