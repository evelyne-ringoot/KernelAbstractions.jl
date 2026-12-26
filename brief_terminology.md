# Making the MXU terms consistent

The terms are defined in [MXU.md](MXU.md#terms). This brief lists where code, comments, docs,
messages, tests, examples, briefs and the PR draft don't use them yet, to be fixed before merge.
Change only wording and internal names; `factor` stays optional. List any rename of a documented
backend hook, any change to an exported name and any change to an example keyword for the user
first. Where an item proposes "piece", use the wording in MXU.md.

The list was made at `0f3b197`, read-only, before the unit grid (`d9b998a`) rewrote part of
`src/mxu_workgroup.jl`. Line numbers move: find each item by its quoted wording.

## Main problems
- **Several words for units and for a unit's instruction tiles.** `slot`, `owner`, `owners`,
  `per_owner`, `tile` (numbers pieces) and `rows` (counts pieces) in `src/mxu_workgroup.jl`.
  `mxu_resident_fragments` loops over pieces, not fragments. `mxu_operation`/`op` returns the piece.
  `MXUTileView` in `src/mxu_lane.jl` is a piece. "Cooperating unit", "cooperating subgroup",
  "subgroups", "warp" and "owner" mean unit, also in the public docstrings of `@mxumem`,
  `mxu_width`, `mxu_index` and `mxu_count`.
- **"Tile" for five things:** the block tile (also "workgroup tile", "declared tile", "logical
  tile", "output rectangle"), the caller's region, the K slice of a load ("K tile", "K panel"),
  a piece, and a clipped region.
- **"Fragment" for things that are not one lane's registers:** "a warp owns one output
  fragment", "a factor counts native fragments", "an `mma.sync` fragment for a whole warp",
  "composed fragment".
- **"Unit" for something else:** CUDACoreExt's `c_chunks` calls four warps a unit.
- **Messages:** "Computing MXU tiles in software", "MXU tiles must have shapes…", "MXUs of
  $width work-items".

## Open questions
Ask the user. The proposals are not decided. Add each answer to MXU.md's terms.

| # | Question | Proposal |
| --- | --- | --- |
| 1 | Does an instruction tile include A and B? Terms define it as C's block, but a fragment is a register of "an instruction tile's A, B or C", and the code counts "K instruction tiles". | The instruction tile is the instruction's m×k A, k×n B and m×n C blocks. |
| 2 | "Unit" (lanes) collides with "matrix unit" (hardware). | "MXU" or "matrix instruction" for the hardware; never "matrix unit". |
| 3 | "Lane" is not defined. | A lane is one work-item of a unit. |
| 4 | B200 (`tcgen05`, the whole workgroup issues) and Hopper (`wgmma`, a warpgroup) don't fit "unit". Undefined phrases: "lane-based schedule", "native grouping", "native schedule". | Two paths: the register path (fragments in registers: `mma.sync`, MFMA/WMMA, `dpas`, software) and the shared-memory path (`wgmma`, `tcgen05`). Drop the undefined phrases. |
| 5 | Composite instructions: Volta's 32×8×4 is four hardware instructions, Intel's 8×32×16 two. | One instruction is one `mxu_shapes` entry. |
| 6 | No name for the K slice of one load ("step", "K step", "K tile", "K panel", "depth"). | Step, as the example keyword. "Panel" only in backends. |
| 7 | Is "piece" needed? | Decided: no (MXU.md). Open: the identifier for a p×q block of instruction tiles, if the code still needs one. |
| 8 | "Native" has three meanings. | Only "hardware, not software". |
| 9 | "Plan", "config", "operation", "op" overlap. | "Config" for `MXUConfig`. Renaming the backend hook `mxu_operation` is the user's decision. |
| 10 | What do user docs call the block tile? | Block tile. The example keyword `tile` stays, documented as the block tile. |
| 11 | Thread or work-item? | Work-item. Thread only inside a backend. |

## Side notes, not terminology
- Hopper (`wgmma`) also ignores `factor`. The `@mxumem` docstring and kernels.md mention only B200.
- draft_pr.md documents `factor=(p,q[,d])`, but `mxu_workgroup_config` rejects a third element.

## List
Key: **Pri** H is a wrong or conflicting term, L a loose wording. **API** Y is an exported or
`public` name or its docstring, B a documented backend hook or internal, E an example keyword or
benchmark argument, M a warning or error text, – prose or a comment.

### MXU.md (agent docs)

| Line | Current wording | Agreed term / fix | Category | API | Pri |
|---|---|---|---|---|---|
| 12–14 vs 19 | The instruction tile is "the C block of one MXU instruction", but a fragment is the registers of "an instruction tile's A, B or C". | These two definitions disagree on whether an instruction tile has A and B parts. See Q1. | agent docs | – | H |
| 15 | Unit: "the lanes that execute one MXU instruction together" | "Lane" is not defined. The definition doesn't fit B200, whose unit is the whole workgroup while one work-item issues. See Q3 and Q4. | agent docs | – | H |
| 31 | "KA splits the tile and handles bounds" | "splits the block tile into pieces" | agent docs | – | H |
| 35 | "Dispatch to named native operations" | instructions | agent docs | – | H |
| 38 | "Share a coordinate map when ownership agrees" | "when lane layouts agree" | agent docs | – | L |
| 42 | "clipped tiles" | clipped regions | agent docs | – | L |
| 44–45 | "per-element calls in a composed fragment" | "in a piece" (a fragment is one lane's registers of one instruction tile) | agent docs | – | H |

AGENTS.md: nothing to fix.

### src/mxu.jl

| Line | Current wording | Agreed term / fix | Category | API | Pri |
|---|---|---|---|---|---|
| 4 | "`MXUConfig` describes a workgroup tile, one cooperating unit's tile or a native instruction" | "a block tile, a unit's piece or an instruction" | comment | – | H |
| 9 | "Instruction is another plan" | The type is MXUConfig, not a plan. For a block-tile config, this parameter holds the piece config (see mxu_workgroup.jl:88). | comment | – | H |
| 22 | `native_shape` | `shape` (an instruction shape) | identifier | N | L |
| 26 | "specialize on the declared tile and workgroup size" | block tile | comment | – | L |
| 28 | Argument `tile` of `mxu_instruction(backend, tile, items, declarations)` | `block` (the block-tile config) | identifier | B (implementations.md:172) | L |
| 31 | `limit, native, repeat` in `mxu_piece_shape` | `native` → `instruction`, `repeat` → `factor` | identifier | N | L |
| 36 | "the first element of the caller's tile" | "of the region" | comment | – | H |
| 42 | `mxu_get` docstring: "of the tile … outside the tile" | of `X` (the region) | user docs | B (api.md:151) | H |
| 53 | `mxu_set!` docstring: "tile position `(i,j)` … inside the tile" | region | user docs | B (api.md:152) | H |
| 64–65 | "A complete one-based tile of the requested type" | region | comment | – | L |
| 86–87 | "maps each element to the caller's tile … a one-based tile origin" | "to its instruction tile, at a one-based origin in the region" | comment | – | H |

### src/mxu_lane.jl

| Line | Current wording | Agreed term / fix | Category | API | Pri |
|---|---|---|---|---|---|
| 2 | "the lanes of one cooperating unit" | unit | comment | – | H |
| 4 | "A unit can cover its output tile with several matrix instructions" | "its piece with several instruction tiles" | comment | – | H |
| 5 | "accumulates across the K instruction tiles" | The instruction tile is a C block, so it has no K tiles. These are the instruction's K steps. See Q1. | comment | – | H |
| 9–10 | "With P, Q, R instruction tiles along M, N, K" | Same issue as line 5: R counts K steps. | comment | – | H |
| 11 | `LaneMXU`, the config of a piece on the lane path | optionally `PieceMXU` | identifier | N | L |
| 14 | "the number of its tiles along M, N and K" | instruction tiles (and K steps) | comment | – | L |
| 30–31 | `MXUTileView`: "Restrict fragment reads and writes to this tile" | It views a piece: `MXUPieceView`, "to this piece" | identifier | N | H |
| 37–46, 53 | Variable `tile::MXUTileView` | `piece` | identifier | N | H |
| 42 | "A whole block covers its tiles, so their reads skip the tile's bounds" | "A whole region covers its pieces … the piece's bounds" | comment | – | H |
| 68–70 | "over the K instruction tiles … beyond 32 tiles … one K term per tile" | K steps of the instruction | comment | – | L |

### src/mxu_fallback.jl

| Line | Current wording | Agreed term / fix | Category | API | Pri |
|---|---|---|---|---|---|
| 7 | "The workgroup tile assignment" | "the assignment of pieces to units" | comment | – | H |
| 13–14 | `SoftMXU` docstring: "fragment operations … the same tile assignment" | "piece assignment" | user docs | B (api.md:149) | H |
| 16 | "One step updates `W` rows of one column for one K index" | "One instruction …" ("step" means the declared K slice elsewhere) | user docs | B | H |

### src/mxu_workgroup.jl

| Line | Current wording | Agreed term / fix | Category | API | Pri |
|---|---|---|---|---|---|
| 4 | "the outer loop over K tiles" | K steps (see Q6) | comment | – | H |
| 5 | "the `@mxumem` tile shape" | the declared shape `(M,N,K)` | comment | – | L |
| 6 | "across input tile pairs" | "pairs of A and B regions" | comment | – | H |
| 23–24 | `@mxumem` docstring: "`factor` groups instruction tiles per cooperating unit on the lane-based schedule. A whole-workgroup instruction uses its native grouping." | "`factor=(p,q)` makes each unit's piece p×q instruction tiles." Also: "cooperating unit" → unit; "lane-based schedule", "native grouping" and "whole-workgroup instruction" are not defined; Hopper also ignores `factor` (side note S1). | user docs | Y | H |
| 58 | `values::Values  # one value per resident slot` | "one value per piece of this unit" | comment | Y (field of public `MXUArea`) | H |
| 75–76 | `tile = MXUConfig{shape..., TA, TC, width}`, passed as `tile` | `block` | identifier | N | L |
| 80 | Warning "Computing MXU tiles in software" | For example "Computing MXU instructions in software". The test regex at test/mxu_workgroup.jl:548–552 matches this text. | identifier | M | L |
| 87–88 | `per_owner` | `piece` | identifier | N | H |
| 88–90 | The block config's `Instruction` parameter holds the piece config. `mxu_instruction(cfg)` therefore returns a piece, which runtests.jl:2009 calls `piece`. | Name this level, e.g. a `Piece` parameter or a `mxu_piece(cfg)` accessor. | identifier | B (`MXUConfig` in implementations.md:125) | H |
| 100 | `mxu_shape` docstring: "The whole workgroup's declared tile shape `(M,N,K)`" | "The declared `(M,N,K)`; `(M,N)` is the block tile" | user docs | Y | H |
| 107 | `mxu_width` docstring: "work-items that cooperate on one native or software operation" | "The number of work-items in one unit" | user docs | Y | H |
| 114 | `mxu_index` docstring: "The 1-based cooperating unit number" | "The 1-based index of this work-item's unit" | user docs | Y | H |
| 121 | `mxu_count` docstring: "The number of cooperating units" | units | user docs | Y | H |
| 127 | "The releasing warp must finish" | "The work-items that release the storage" (no warp outside a backend) | comment | – | H |
| 129 | Error "MXU tiles must have shapes (m,k), (k,n), (m,n)" | "MXU regions must have …" | identifier | M | H |
| 132 | "Each owner applies one instruction, or a piece of several, to its rectangles" | "Each unit applies its piece to its regions" | comment | – | H |
| 133–136 (and `op` at 149, 172–183, 240–242, 258–260, 275–276) | `mxu_operation(work)` returns the piece config as `op`. "Operation" means piece here but instruction at line 107. | For example `mxu_piece(work)` and `piece` | identifier | B (implementations.md:174) | H |
| 137 | "Lanes holding native fragments can read whole blocks" | "whole regions"; "native" means hardware, as opposed to software (Q8) | comment | – | L |
| 141–142 | "Each cooperating unit holds the values of the rectangles assigned to it" | "Each unit holds the fragments of its pieces" | comment | – | H |
| 148 | `mxu_resident_fragments` iterates over this unit's pieces, not over fragments | For example `mxu_foreach_piece` or `mxu_unit_pieces` | identifier | N | H |
| 151 | `rows, owners = cld(M, m), mxu_count(work)` | `rows` counts pieces along M (`pieces_down`); `owners` → `units` | identifier | N | H |
| 152–155 | `slot` is the unit's piece number; `tile` is the workgroup's piece number | `piece`; `tile` → `index` | identifier | N | H |
| 159 | "The rectangle of A, B or C that a unit's piece at (i, j) covers" | There is no agreed term for this (Q6). "Rectangle" is a synonym. | comment | – | H |
| 169–170 | "Clipped tiles, short steps and software" | clipped regions | comment | – | L |
| 177 | "Every piece lies inside the block and every instruction inside its piece" | block tile; instruction tile | comment | – | L |
| 205 | "gives each slot a constant index" | "each piece" | comment | – | H |
| 208–209, 240–242, 258–260, 275–276 | Closure argument `slot` | `piece` | identifier | N | H |

### src/KernelAbstractions.jl, src/launch.jl, src/backend_launch.jl

| File:Line | Current wording | Agreed term / fix | Category | API | Pri |
|---|---|---|---|---|---|
| KernelAbstractions.jl:292 | `@uniform` docstring: "can use a completed tile update" | "a completed MXU call" | user docs | Y | L |
| launch.jl:46 | `MXULaunch` docstring: "carrying the plans of the kernel's `@mxumem` declarations" | configurations (Q9) | user docs | B (api.md:148) | L |
| launch.jl:109–110 | "gives register fragments consecutive work-items … room for whole cooperating units" | "gives each unit consecutive work-items … whole units" | comment | – | H |
| launch.jl:121 | Warning "This kernel uses MXUs of $width work-items" | "units of $width work-items". MXU means the hardware here (Q2). | identifier | M | H |
| backend_launch.jl:333–334 | "Round the physical 1-D group up to complete cooperating units" | units | comment | – | H |

### ext/CUDACoreExt.jl (backend: warp and warpgroup are allowed)

| Line | Current wording | Agreed term / fix | Category | API | Pri |
|---|---|---|---|---|---|
| 3 | "the same workgroup tile update" | block tile | comment | – | L |
| 18 | "A warp owns one output fragment" | "A warp (the unit) computes one instruction tile". A fragment is one lane's part. | comment | – | H |
| 25 | "For four m8n8k4 tiles, bits 2–3 of the lane select the tile" | These are hardware tiles inside KA's 32×8 instruction tile (Q5). | comment | – | L |
| 104–105 | "A native schedule reserves … The caller owns the tile." | "Native schedule" is not defined (Q4). "The caller owns C". | comment | – | H |
| 118 | "The rows, columns and K depth of one unit's operation" | "of one unit's piece" | comment | – | H |
| 128 | "for a validated tile and workgroup size" | block tile | comment | – | L |
| 158, 161–162 | Argument `tile`; `native` holds the SM90 instruction marker | `block`; `wgmma` | identifier | N | L |
| 269–276 | In `c_chunks`, `unit, band = divrem(warp, 4)` and `units = Threads ÷ 128` mean a set of four warps that splits the TMEM columns. On SM100, KA's unit is the whole workgroup (`mxu_count` = 1). | `warpgroup`/`warpgroups` or `set`/`sets` | identifier | N | H |
| 319 | "This whole-workgroup owner performs each phase of KA's common output loop" | "whole-workgroup unit"; "output loop" is not defined | comment | – | H |

### ext/AMDGPUExt.jl, ext/oneAPIExt.jl

| File:Line | Current wording | Agreed term / fix | Category | API | Pri |
|---|---|---|---|---|---|
| AMDGPUExt.jl:12 | "both produce a 16×16 tile" | instruction tile | comment | – | L |
| oneAPIExt.jl:3 | "implements the workgroup tile update" | block tile | comment | – | L |

### test/mxu_workgroup.jl

| Line | Current wording | Agreed term / fix | Category | API | Pri |
|---|---|---|---|---|---|
| 1 | "the same workgroup tile contract" | "the MXU contract" | test | – | L |
| 27 | "two unrelated rectangles of the output, then supplies two K panels to each" | "two block tiles of C"; K steps | test | – | H |
| 40 (used at 42, 58, 63, 78, 86, 91) | `lane, width = @index(Local, Linear), mxu_width(c) * mxu_count(c)` | `lane` is the workgroup-local index and `width` the physical group size, not a unit's lane or `mxu_width`: `item`, `items` | test | – | H |
| 165, 397, 400–401, 405, 411, 414 | `workgroup_mxu_owners!`, testset "workgroup-local owners", variable `owners` | units | test | – | H |
| 262 | "The tile positions of every lane's registers" | instruction-tile positions | test | – | L |
| 296 | "for FP16 tiles whose shape and group size it accepts" | block tiles | test | – | L |
| 300–301, 415 | `subgroup` holds the unit width; the label `:warp` stands for mma.sync | `width`; `:mma_sync` (the label is backend-specific) | test | – | L |
| 319 | "An optional native grouping changes the per-owner pieces, never the workgroup tile" | "`factor` changes each unit's piece, never the block tile". Here "native grouping" means `factor`; in kernels.md:343 it means the opposite. | test | – | H |
| 340–341 | "rounds up to three warps or two 64-lane waves … one whole-workgroup owner" | "three 32-lane or two 64-lane units … one whole-workgroup unit" | test | – | H |
| 466 | Testset "seed C before the first K panel" | K step | test | – | L |
| 477 | "each tile declares a K that fits one" | each block tile | test | – | L |
| 547 | Helper `plan(...)` for `mxu_workgroup_config` | `config` (Q9) | test | – | L |
| 548–552 | Regex "Computing MXU tiles in software" | Follows the warning text at mxu_workgroup.jl:80 | test | – | L |
| 563 | Testset "lane layouts cover … tiles of $shape" | instruction tiles | test | – | L |
| 602–603 | "at the edges of a composed native piece" | piece | test | – | L |
| 668 | "read whole blocks where every K step lies inside them" | whole regions | test | – | L |

### test/runtests.jl

| Line | Current wording | Agreed term / fix | Category | API | Pri |
|---|---|---|---|---|---|
| 1915–1916 | "instructions that multiply blocks of two shapes, on its sub-groups of 8 work-items" | instruction shapes; "units of 8 work-items" | test | – | L |
| 2002, 2008 | Testset "workgroup MXU planning"; helper `plan` | configuration (Q9) | test | – | L |
| 2010–2011 | `tile = MXUConfig{16, 6, 4, …}` | `block` | test | – | L |
| 2032–2033 | "A region that fills a block of whole instructions" | "whole instruction tiles" (or pieces) | test | – | L |

### examples

| File:Line | Current wording | Agreed term / fix | Category | API | Pri |
|---|---|---|---|---|---|
| tensor_matmul.jl:6 | "updates one 64×64 tile of C" | block tile, if the user docs adopt the term (Q10) | comment | – | L |
| tensor_matmul_shared.jl:12 (used at 13, 28) | `lane, threads = @index(Local, Linear), mxu_width(c) * mxu_count(c)` | `lane` is the workgroup index, and "threads" should be work-items: `item`, `items` | identifier | – | H |
| tensor_matmul_optimized.jl:10–12 | `tile_shape`, `tile_axis` | block-tile helpers, but `tile_axis` also slices K steps (lines 43–44) | identifier | N | L |
| tensor_matmul_optimized.jl:16 | "The workgroup chooses one output rectangle" | block tile | comment | – | H |
| tensor_matmul_optimized.jl:29 | "A tile inside C reads its whole steps" | "A block tile inside C" | comment | – | L |
| tensor_matmul_optimized.jl:43–44 | `tile_axis(A, 2, k, Step)` slices a K step | a separate name, or a neutral `chunk_axis` | identifier | N | H |
| tensor_matmul_optimized.jl:53–57 | `tile_parent` keeps gathered views on the parent and has nothing to do with tiles | e.g. `gather_parent` | identifier | N | L |
| tensor_matmul_optimized.jl:60–63 | `optimized_matmul!` docstring: "computes one `tile` of C … groups register instructions per cooperating unit by `factor`" | block tile; "`factor` makes each unit's piece p×q instruction tiles"; unit | user docs | E (keyword `tile`) | H |
| tensor_matmul_benchmark.jl:7, 24, 57–59, 139 | CLI argument and table column `tile` | block tile (follows the example keyword) | identifier | E | L |
| tensor_matmul_benchmark.jl:160–161 | `tile = MXUConfig{64, 64, 64, …}` | `block` | identifier | N | L |
| tensor_matmul_benchmark.jl:175 | Row label "MXU, 64×64×8 workgroup tile" | "64×64 block tile, K = 8" | identifier | M (output) | L |

### docs/src/kernels.md (user docs)

| Line | Current wording | Agreed term / fix | Category | API | Pri |
|---|---|---|---|---|---|
| 258 | "the **whole workgroup's** tile size `(M,N,K)`" | Used before its definition at 301. The block tile is `(M,N)`; define it here. | user docs | – | H |
| 261 | "assigns the work inside that tile to its matrix-multiply units (MXUs)" | Here MXU means the hardware, while "unit" means a set of lanes (Q2). | user docs | – | H |
| 291 | "partial tiles" | partial block tiles | user docs | – | L |
| 301–304 | "The **workgroup tile** … An **instruction tile** is the matrix shape one native instruction handles … each **lane** (a participating thread) holds a **fragment**" | block tile; the instruction tile is the C block (MXU.md); "lane" should be work-item, not thread. These definitions come after the first uses at 258–291, and unit and piece are missing. | user docs | – | H |
| 318 | "Define the tile coordinates" | block tile | user docs | – | L |
| 321 | "accumulate successive global tiles into it" | "successive A and B regions" (K steps) | user docs | – | H |
| 334 | "The default lets the backend group native instructions. On the lane-based schedule" | "the backend chooses the piece"; "lane-based schedule" is not defined (Q4) | user docs | – | H |
| 336–337 | "makes one cooperating unit compute … its output piece" | unit; piece | user docs | – | H |
| 341, 350 | "Two pieces cover a `64×64` output"; "a 64×64 output" | block tile | user docs | – | L |
| 343 | "B200's whole-workgroup instruction uses its native grouping for any `factor`" | "Native grouping" is not defined and means `factor` at test:319. Hopper `wgmma` also ignores `factor` (S1). | user docs | – | H |
| 346–347 | "the declared whole-workgroup shape. `mxu_width(c)` is the number of work-items taking part in one cooperating unit" | unit | user docs | – | H |
| 348–349 | "On a warp-based NVIDIA path" | "On the `mma.sync` path". This is a backend example, but "warp-based" names the unit by the backend's word. | user docs | – | L |
| 356–357 | "uses warp register instructions" | uses `mma.sync` | user docs | – | L |
| 361 | "A workgroup executes each tile update collectively" | "each MXU call" | user docs | – | L |
| 362–363 | "rounded up to a whole cooperating subgroup" | "a whole unit" | user docs | – | H |
| 366 | "every physical lane" | every physical work-item | user docs | – | L |
| 369 | "divisible by the subgroup width" | `mxu_width(c)`, the unit width | user docs | – | H |
| 390–391 | "Operand and output tiles can use any of the eight combinations" | "The A, B and C regions …" | user docs | – | H |

### docs/src/api.md, docs/src/index.md, README.md

| File:Line | Current wording | Agreed term / fix | Category | API | Pri |
|---|---|---|---|---|---|
| api.md:27 | "update matrix tiles chosen by the kernel" | regions (or block tiles) | user docs | – | H |
| index.md:238–240 | "declares the logical tile … distributes each tile to native matrix instructions" | block tile | user docs | – | H |
| README.md:36–37 | "load caller-selected blocks into them" | regions | user docs | – | L |

### docs/src/implementations.md (backend author docs)

| Line | Current wording | Agreed term / fix | Category | API | Pri |
|---|---|---|---|---|---|
| 111–113 | "rounds the hardware workgroup up to whole subgroups … assigns register fragments within each caller-selected tile" | "whole units … assigns pieces to units within each block tile" | user docs | – | H |
| 121 | "otherwise tries warp MMA" | `mma.sync` | user docs | – | L |
| 129 | "Supported native `(M,N,K)` shapes" | instruction shapes | user docs | B | L |
| 147–148 | "splits into whole pieces and instructions … Clipped tiles" | instruction tiles; clipped regions | user docs | – | H |
| 160–161 | "The register schedule assigns pieces to consecutive groups of lanes. Different subgroups can receive different numbers of pieces." | "assigns pieces to units. Different units …"; "register schedule" is not defined | user docs | – | H |
| 165–166 | "in the same order in every subgroup" | every unit (KI's subgroups are legitimately mentioned at 161–164) | user docs | – | L |
| 172 | Hook `mxu_instruction(backend, tile, items, declarations)`, "tile dimensions" | block tile | user docs | B | L |
| 174 | "`mxu_operation(work)` … Give KA the operation … The whole workgroup owns one output piece." | piece; "is one unit with one piece" | user docs | B | H |
| 181–182 | "Every subgroup must reach workgroup barriers, including subgroups with no output piece." | "Every unit … units with no piece" | user docs | – | H |

### draft_pr.md (PR draft)

| Line | Current wording | Agreed term / fix | Category | API | Pri |
|---|---|---|---|---|---|
| 3 | "through a number of warps in sync of a user-selected number of tiles. Padding of tiles and threads" | units; block tiles or pieces; work-items | PR draft | – | H |
| 5 | "parameters (tiles)" | "parameters (block tile, factor, step)" | PR draft | – | L |
| 11 | "that live tile" | block tile | PR draft | – | L |
| 47–48 | "`mxu_shape(c)` is the declared tile … the threads per unit" | "the declared `(M,N,K)` … the work-items per unit" | PR draft | – | H |
| 59 | "chooses the output rectangle" | block tile | PR draft | – | H |
| 63 | "covers the declared tile" | block tile | PR draft | – | L |
| 77–78 | "KA assigns output pieces to the warps … `factor=(p,q[,d])` groups instructions within the declared shape" | "pieces to units (warps)". The code rejects a third factor element (mxu_workgroup.jl:70). "`factor` makes each unit's piece p×q instruction tiles". | PR draft | – | H |
| 82, 123 | "the warp instructions", "warp-instruction cases" | `mma.sync` | PR draft | – | L |
| 90 | "on the same schedule" | Not defined (Q4) | PR draft | – | L |
| 101, 354 | "output tiles of 64×64 …", "a 128×256 tile" | block tiles | PR draft | – | L |
| 121, 365 | "16 user-selected panels", "K panels in multiples of 16", "a clipped edge tile" | K steps; a clipped region | PR draft | – | H |
| 196, 200–208 | Example keyword `tile` | block tile (keyword name, Q10) | PR draft | E | L |
| 198 | "A factor counts native fragments: 16×8 outputs on NVIDIA, 8×32 on Max 1550 and 16×16 on AMD" | "counts instruction tiles" | PR draft | – | H |
| 377–381 | "transpose an `mma.sync` fragment for a whole warp … one `ldmatrix` per fragment" | "the fragments of a whole unit (warp) … per instruction tile of A" | PR draft | – | H |
| 421, 427 | "clipped tiles", "for the precision, tile and workgroup size" | clipped regions; block tile | PR draft | – | L |

### Briefs

| File:Line | Current wording | Agreed term / fix | Category | API | Pri |
|---|---|---|---|---|---|
| brief_hardware_agents.md:10 | "These retain every output fragment a wave owns across the steps." | "the C fragments of every unit's pieces". The brief is AMD-specific, so "wave" may stay as the unit's lane count. | agent docs | – | H |
| brief_hardware_agents.md:102–103 | "full and clipped tiles" | regions | agent docs | – | L |
| brief_hardware_agents.md:122–123 | "whole-workgroup FP16 tiles" | block tiles | agent docs | – | L |
| brief_api_confirm.md:29 | "that the tile accepts" | block tile | agent docs | – | L |
| brief_backend_instructions.md:26 | "one tile and one step" (backend package tests) | instruction tile | agent docs | – | L |

Not flagged: stampede3.md, AGENTS.md and brief_backend_instructions.md's backend vocabulary ("fragment types" of AMDGPU.jl, `ldmatrix` "fragment loads"). Also not flagged: `warp_*` helpers in CUDACoreExt, wave and wavefront in AMD-specific code and briefs, sub-groups in oneAPIExt, and the per-instruction hardware column of the draft's table (draft_pr.md:100–105).

### Counts

Rows per file and category. A row can cover several lines.

| File | identifier | comment | user docs | agent docs | PR draft | test | Total | H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MXU.md | | | | 7 | | | 7 | 5 |
| src/mxu.jl | 3 | 6 | 2 | | | | 11 | 6 |
| src/mxu_lane.jl | 3 | 7 | | | | | 10 | 7 |
| src/mxu_fallback.jl | | 1 | 2 | | | | 3 | 3 |
| src/mxu_workgroup.jl | 10 | 12 | 5 | | | | 27 | 21 |
| src/KernelAbstractions.jl | | | 1 | | | | 1 | 0 |
| src/launch.jl | 1 | 1 | 1 | | | | 3 | 2 |
| src/backend_launch.jl | | 1 | | | | | 1 | 1 |
| ext/CUDACoreExt.jl | 2 | 7 | | | | | 9 | 5 |
| ext/AMDGPUExt.jl | | 1 | | | | | 1 | 0 |
| ext/oneAPIExt.jl | | 1 | | | | | 1 | 0 |
| test/mxu_workgroup.jl | | | | | | 16 | 16 | 5 |
| test/runtests.jl | | | | | | 4 | 4 | 0 |
| examples/tensor_matmul.jl | | 1 | | | | | 1 | 0 |
| examples/tensor_matmul_shared.jl | 1 | | | | | | 1 | 1 |
| examples/tensor_matmul_optimized.jl | 3 | 2 | 1 | | | | 6 | 3 |
| examples/tensor_matmul_benchmark.jl | 3 | | | | | | 3 | 0 |
| docs/src/kernels.md | | | 18 | | | | 18 | 11 |
| docs/src/api.md | | | 1 | | | | 1 | 1 |
| docs/src/index.md | | | 1 | | | | 1 | 1 |
| README.md | | | 1 | | | | 1 | 0 |
| docs/src/implementations.md | | | 9 | | | | 9 | 5 |
| draft_pr.md | | | | | 15 | | 15 | 7 |
| brief_hardware_agents.md | | | | 3 | | | 3 | 1 |
| brief_api_confirm.md | | | | 1 | | | 1 | 0 |
| brief_backend_instructions.md | | | | 1 | | | 1 | 0 |
| **Total** | **26** | **40** | **42** | **12** | **15** | **20** | **155** | **85** |

API impact:
- **Public (Y).** Docstrings of `@mxumem`, `mxu_shape`, `mxu_width`, `mxu_index`, `mxu_count` and `@uniform`, plus the comment on `MXUArea.values`. No public name needs renaming.
- **Documented backend or internal (B).** The docstrings of `mxu_get`, `mxu_set!`, `SoftMXU` and `MXULaunch`. The `tile` argument of `mxu_instruction` (a name). `mxu_operation`, which a rename would change for backends. `MXUConfig`'s `Instruction` parameter, which holds the piece. implementations.md:129 (shape wording).
- **Messages (M).** The two warnings and one error in src, plus the benchmark row label.
- **Example API (E).** The keyword `tile` of `optimized_matmul!` and the benchmark CLI.
