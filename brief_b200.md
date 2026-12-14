# B200 handoff: verify two changes, then the open code reductions

Suggestions from the branch review of 2026-12-13 that change the SM100 (`tcgen05`) path of
`ext/CUDACoreExt.jl`. Stampede3 has no B200, so the table below is not applied. Line numbers
refer to `9b93bba`. Savings are the reviewer's estimates.

## Verify first: two changes already in the tree, never run on a B200

Both came in on 2026-12-14 with the whole-block reads in core. Check them before anything else.

- **Panel source (A6 below).** `vector_source` now takes the address and column stride of A
  and B from core's `KA.mxu_dense` instead of the extension's own `global_source`. In the PTX
  of a 64×64×64 launch on a 16×16 workgroup, aligned global operands must still give the same
  async panel copies from the same addresses as `9b93bba`, with the same `tcgen05`
  instructions. Shared, strided or unaligned operands must still take the element-wise copy.
- **Warp fallback.** An 8×8 launch and a kernel with several workspaces use `mma.sync` on a
  B200. Its K loop now reads A and B without bounds checks when every K step lies inside
  them (`mxu_update_fragment` for `MXUConfig` in `src/mxu_workgroup.jl`). The `tcgen05`
  operation is a workspace, so its loop is unchanged. Compare timings with `9b93bba`.

Run the three steps below on the tree as it is. The suite has three more checks than at
`9b93bba` (aligned views inside NaN-filled parents), so expect 250. The B200 rows of
`draft_pr.md` were measured before these changes: confirm or replace them.

For each one: apply it alone, then on a B200 compiled for `sm_100a`

1. run the shared suite (`test/mxu_workgroup.jl`, 247 checks at `9b93bba`),
2. diff the PTX of the public kernel against `9b93bba` (`KernelAbstractions.@device_code_native`),
3. rerun `examples/tensor_matmul_benchmark.jl dense` and compare with `draft_pr.md`.

| # | Lines | Change | Saves | Risk |
| --- | --- | --- | ---: | --- |
| A1 | 113-121, 143-148 | Choose the SM100 schedule in one host function | ~6 | low |
| A2 | 129-157 | Collapse the one-row precision table | ~10 | low |
| A4 | 104, 115, 161 | Store the physical workgroup size once | ~3 | low |
| A3 | ten `@asmcall` sites | Thin `@ptx` macro for the repeated arguments | 0-3 | low |
| B3 | `src/mxu.jl` 66-84 | Move the `Val{Full}` fast path into the extension | ~3 | medium |

## A1. Schedule as one host function

Five `KA.mxu_instruction` methods pass `::Type{SM100MMA}` in the hook's `declarations` slot as
a private tag and dispatch on `Val{T}` of a run-time integer. Replace them by plain host code.
Device code is untouched, so the PTX must be identical.

```julia
function sm100_depth(M, N, K, items)   # K terms staged per panel
    (M, N, K) == (64, 64, 64) && return 16      # leaves room for the caller's shared operands
    (M, N, items) == (64, 64, 256) && return 128
    return (M, N, items) in ((128, 128, 256), (128, 256, 256), (128, 256, 384)) ? 32 : nothing
end
# In the hook: nothing -> mxu_register_instruction(b, tile),
# otherwise SM100MMA{depth, 32 * cld(items, 32)}.
```

Check that every shape and workgroup size in the "owners" testset still selects the same
instruction type as before.

## A2. One-row table

The loop over `((Float16, Float32, tcgen05_f16, 16, 0, 1),)` evaluates two methods for a
single row, while `kind::f16` stays hand-written in `tcgen05_f16`. A second precision could
not come from the table alone. Either complete the table, or collapse it into one
`issue_mma!` for `SM100Config{M, N, K, Float16, Float32, D}` with the same constants.

## A4. Physical workgroup size stored three times

It is a parameter of `SM100MMA{Depth, Threads}` (recomputed at line 115), of
`SM100Panel{Rows, Cols, Threads}`, and of core's `MXUWorkspace{..., Items}`. Pass the
`Val{Items}` that `mxu_workspace` already holds to `mxu_storage`; `Threads` can then leave
`SM100MMA` and `geometry`. It must stay a compile-time constant: check the copy loop in
`mxu_load_operand` still unrolls.

## A3. Thin macro for side-effecting PTX

Ten of eleven `@asmcall` sites repeat `"r,...,~{memory}", true, Cvoid, Tuple{UInt32, ...}`. A
four-line `@ptx asm operands...` can fill those in. `@macroexpand` shows whether the
`@asmcall` arguments are unchanged, without a GPU; only the B200 run shows that the result
still assembles.

## B3. `Val{Full}` in the shared loader

Only SM100 passes this flag to `mxu_load_values` and `mxu_store_c_values!`. A wrapper type in
the extension with its own `mxu_get`/`mxu_set!`, returned by `full_c`, would take the fast
path out of generic code. It is the tensor-memory seed and store path and relies on union
splitting, so keep it only if PTX and timings are unchanged.

## A6. Core's dense source for the panel copies (applied 2026-12-14, not run on a B200)

`global_source` repeated what core now has: `KA.mxu_dense(X)` returns the address and column
stride of a dense device matrix and reindexes unit-range views. The extension now defines
`KA.mxu_dense` for `CUDACore.Const` and `CuDeviceMatrix{T, AS.Global}`, and `vector_source`
takes its address and stride from the returned `MXUDense`. 7 lines shorter (354 to 347). It
only serves the B200 panel path: its PTX and timings have to be checked there.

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
