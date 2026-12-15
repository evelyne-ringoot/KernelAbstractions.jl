# B200 handoff: SM100 reductions applied and verified

The review of 2026-12-13 proposed code reductions for the SM100 (`tcgen05`) path of
`ext/CUDACoreExt.jl`. A1–A4 are applied. B3 was tried and dropped. On 2026-12-14 an
AICR B200 (`sm_100a`, driver 620.70.06, CUDACore 6.6.0, `ptxas` 13.5.79, cuBLAS 13.11.0)
ran each change alone on `2688230`, then all of them together, against `2688230` and `9b93bba`.

For each variant it ran:

1. the shared suite,
2. instruction selection for 4,800 combinations of precision, tile, workgroup size and
   workspace count,
3. the PTX of seven public launches, with `ptxas -v` for registers, shared memory and spills.
   The launches were a 64³ update on a 16×16 workgroup with aligned, strided and unaligned A,
   the 8×8 warp fallback, and `optimized_matmul!` at 1024², 1031² and 4096²,
4. `examples/tensor_matmul_benchmark.jl dense` twice on one GPU, in forward then reverse order.

## Result

| # | Change | Lines | PTX vs `2688230` | Suite |
| --- | --- | ---: | --- | ---: |
| A1 | Choose the SM100 depth in one host function, `sm100_depth` | −5 | identical | 250 |
| A2 | One FP16 → FP32 `issue_mma!` instead of the one-row table | −8 | identical | 250 |
| A4 | `Threads` leaves `SM100MMA`; `mxu_storage(cfg, Val(items))` gets the physical size | ±0 | identical | 250 |
| A3 | `@ptx` for the ten memory-ordering `@asmcall`s; `tcgen05.mma` keeps `@asmcall` | −1 | identical | 250 |
| B3 | `Val{Full}` out of the shared loader | +1 | +13 instructions | 250 |
| A1–A4 | Together | −14 | identical | 250 |

Every variant selected the same instruction as `2688230` for all 4,800 combinations.
`CUDACoreExt.jl` went from 347 to 333 lines. A3's expansions were also checked offline:
all ten `@ptx` calls expand to the `@asmcall` they replace.

**B3 was dropped.** Neither core's `MXUWhole` nor a wrapper in the extension kept the PTX.
Union-splitting the wrapper instead of a `Val` flag adds 13 address instructions to each 64³
update (891 → 904; registers unchanged). The resident kernel stays at 1,036/1,147 instructions
but is reordered.

**The two changes that came in with the whole-block reads hold on the B200.** `2688230` passes
250 checks (247 at `9b93bba` plus the three aligned views). Aligned operands still issue two
16-byte `cp.async` panel copies, and strided or unaligned A take the element-wise copy.
`optimized_matmul!` keeps 128 registers with no spills, and 2 fewer PTX instructions than at
`9b93bba`. The single-update launches grew: the 64³ panel update from 757 to 891 instructions
and 63 to 80 registers; the 8×8 warp fallback from 367 to 474 and 78 to 96 registers, with the
second, unchecked K loop. Their extra calls are cold error paths. None spills.

Resident MXU time, faster of the two runs (µs). The run-to-run spread of one variant reaches 12% at 2048².

| Variant | 512² | 1024² | 1031² | 2048² | 4096² |
| --- | ---: | ---: | ---: | ---: | ---: |
| `9b93bba` | 23.3 | 41.9 | 110.2 | 212.0 | 583.2 |
| `2688230` | 23.8 | 42.1 | 111.2 | 203.1 | 566.7 |
| A1–A4 | 24.2 | 42.7 | 110.1 | 210.8 | 567.1 |

The B200 rows of `draft_pr.md` now show the A1–A4 run.

## Also not applied

These change the contract of every register adapter, so they need AMD hardware (or its
offline assembler) and an NVIDIA GPU, and now Intel as well.

- **B2. C as a third operand layout.** An adapter describes C through
  `mxu_accumulator_position` and `mxu_accumulator_type`, which `src/mxu_lane.jl` at once
  recombines into an `MXURegisterLayout`. With `mxu_operand(cfg, Val(:c))` the backend
  contract drops from five methods to three verbs. About 4 lines in core and 1 per adapter.
- **D2. Lane index from core.** `(local_id - 1) % Width` is written in the CUDA and Intel
  extensions and in `src/mxu_fallback.jl`, while AMD reads the hardware lane. A core
  `mxu_lane(cfg)` passed to layouts as `position(lane, e)` makes position maps pure, so one
  host test can check that an adapter's layouts cover the instruction tile. The lane source
  affects bounds-check folding, so diff the PTX and assembly.
- **D4. One `Vec{n, T}` alias in core.** CUDA's `Vec2`, AMD's `Vec` and Intel's `Vec` are the
  same alias.
- **A5. `warp_mma` without `@generated`.** About 3 lines, any NVIDIA tensor-core GPU. It is
  step 6 of `brief_h100.md`.

## Leave alone

The review found these already minimal or deliberately explicit.

- `mxu_words`, `mxu_word` and the `@unroll` in `src/mxu.jl`: they build native vector words
  directly so fragments stay in registers.
- `SM100Panel`'s hand-written indexing, and the SM100 `mxu_load_c` and `mxu_store!` that share
  `c_chunks` but keep direction and fences explicit.
- The warp table and all of `ext/AMDGPUExt.jl`: already a small table plus `@eval`.
- One-shot `mxu_muladd!` beside the resident path. Composing load, update and store adds two
  barriers and touches C for empty K.
- `has_mxu_declarations` with `promote_op`, and the declaration query in `default_forwarders!`
  that `examples/tensor_matmul_optimized.jl` relies on.
