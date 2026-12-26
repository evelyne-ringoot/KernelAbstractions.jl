# Code quality and abstractions on `er/tensorcores`: handover

This brief lists where the MXU code can say the same thing with fewer places that must agree,
and how to change it. It comes from a read-only review of commit `96bde4a` against `1a27f98`, the
last upstream commit under the branch (`git diff 1a27f98..96bde4a`; the local `main` is older).
Three reads went into it, and every finding was checked against the code before it was listed.
Nothing was run. Line numbers are from `96bde4a` and move: find each item by the identifiers it names.

The standard is the [Julia guidelines](julia_guidelines.md) and [MXU.md](MXU.md#reviewing-mxu-abstractions)
("Reviewing MXU abstractions", "General Julia rules"). Read both before the first item. The test
for every change: a reader has fewer things to reconstruct, and a rule has one home.

## Main weaknesses

| Weakness | Items |
| --- | --- |
| One rule written in several places | 2, 4, 13, 14, 17, 23, 25 |
| Names with two meanings | 5, 6, 10, 18, 19, 26, 27 |
| Extensions read core's internals | 1, 3, 12, 22 |
| MXU code inline in upstream functions | 2, 7, 9 |

## Rules for this work

- Every numbered item is a refactor. Results, warnings, errors and the user's API stay as they
  are. What changes behaviour is in "Behaviour changes" and is not yours to decide.
- One item per commit. If an item does not make the code simpler once written, drop it and note why.
- The **API** column says what the item touches outside KA's own code:

  | API | Meaning | Before you start |
  | --- | --- | --- |
  | `none` | No name, signature, doc text or behaviour that a user or a backend package sees. | Go. |
  | `user docs` | Text or example code that the user guide shows. Behaviour stays. | List the change for the user first. |
  | `backend hook` | A function or type that a backend defines or that `docs/src/implementations.md` documents, or a new one. | List the change for the user first. |

- Wording and plain renames belong to `brief_terminology.md`. Do not mix them into these commits.
  If its renames are already in, find the items by the new names. If an item here changes an
  identifier that a row there names, update that row. Where an item needs a new name, use the
  terms of `MXU.md`.
- Tests call many internals by name (`mxu_load_a`, `mxu_whole_input`, `mxu_whole`, `MXUColumn`,
  `MXULaunch{Int32, 8}`, `compiler_options(kernel, launch)`, `mxu_workgroup_config`,
  `c.work.storage.control[1]`, `cuda.tensor_cores`, `cuda.SM90_COLUMNS`, `cuda.WGMMA`,
  `intel.shapes()`). Update the call, keep what the test asserts.
- Follow `AGENTS.md`: notes file outside the repository, jobs through the scheduler, timings judged
  by the fastest launch of a sweep on each side, 5–10% is noise.

## How to check a change

| Check | Run |
| --- | --- |
| `docs build` | The documentation build. |
| `CPU suite` | `Pkg.test` on a CPU node. Covers the macro, the launch, the planning tests and the software path on PoCL. |
| `device` | `CPU suite`, then on the GPU you have: the MXU suite, the instruction in the device code, no call left (`MXU.md` names the three patterns), the fastest tuned launch and the compile time against the commit before. The other vendors re-run later with `brief_api_confirm.md`. |
| `NVIDIA`, `B200`, `H200`, `Max 1550` | The code compiles only there (`H200` stands for an `sm_90a` target). Same as `device` on that hardware. Without it, leave the item and say so. |

## List, in working order

| # | Item | Area | Priority | Check | API |
| --- | --- | --- | --- | --- | --- |
| 1 | Accessor for the launched work-items | core, CUDA, Intel | medium | `CPU suite`, `NVIDIA`, `Max 1550` | `none` |
| 2 | Padded workgroup size computed once | launch | medium | `CPU suite` | `none` |
| 3 | Backend compiler options for an MXU launch | launch, Intel | high | `CPU suite`, `Max 1550` | `backend hook` |
| 4 | Default unit width named once | core | low | `CPU suite` | `none` |
| 5 | `mxu_workgroup_config` does three jobs | core | medium | `CPU suite` | `none` |
| 6 | `workspace` in `src/macros.jl` holds a module | macro | medium | `CPU suite` | `none` |
| 7 | Macro: MXU code out of the upstream functions | macro | high | `CPU suite` | `none` |
| 8 | Comments that contradict the code | core | low | none | `none` |
| 9 | Changes outside the feature | repo | low | none | `none` |
| 10 | Docstrings of the queries name the hidden workspace | core | low | `docs build` | `user docs` |
| 11 | Examples: one home for the shape, fewer helpers | examples | medium | `device` | `user docs` |
| 12 | Hook table matches the code | docs | high | `docs build` | `backend hook` |
| 13 | One table for the two axes of a side | core | high | `device` | `none` |
| 14 | One load function per level | core, CUDA | high | `device`, `B200`, `H200` | `backend hook` |
| 15 | `mxu_whole_input` as methods of one arity | core | medium | `device` | `none` |
| 16 | Element type of a side by name | core | low | `device` | `none` |
| 17 | C's element count from the layout | core | low | `device` | `none` |
| 18 | `MXUColumn` holds a column or a function | core, CUDA, Intel | medium | `NVIDIA`, `Max 1550` | `backend hook` |
| 19 | `mxu_instruction` is a hook and an accessor | core, CUDA | medium | `CPU suite`, `NVIDIA` | `backend hook` |
| 20 | CUDA instruction selection as a list of cases | CUDA | high | `NVIDIA` | `none` |
| 21 | `mma.sync`: device logic out of `@eval`, one name for the grouped shape | CUDA | low | `NVIDIA` | `none` |
| 22 | CUDA file: sections and names | CUDA | medium | `NVIDIA` | `none` |
| 23 | One way to skip per-element bounds checks | core, CUDA | medium | `B200` | `none` |
| 24 | SM100 keeps a constant in shared memory | CUDA | medium | `B200` | `none` |
| 25 | The panel layout rule in one place | CUDA | low | `B200`, `H200` | `none` |
| 26 | `mxu_muladd` for `wgmma` is not the hook | CUDA | low | `H200` | `none` |
| 27 | Intel: names and the 16 lanes | Intel | low | `Max 1550` | `none` |
| 28 | Tests: positional flags and repeated loops | tests | low | `device` | `none` |

## Items

### 1. Accessor for the launched work-items
**Where.** `src/mxu_workgroup.jl` 135. `src/backend_launch.jl` 335. `ext/oneAPIExt.jl` 44.
`ext/CUDACoreExt.jl` 270.
**Now.** Core and two extensions read the number of work-items from the position of a type
parameter: `MXULaunch{T, Width, Configs, Items}` and `MXUWorkspace{Config, Storage, Items}`.
**Change.** `mxu_workitems(launch)` and `mxu_workitems(work)` return it. Use them at the four places.
In CUDA signatures that list five to seven parameters to use one, call `mxu_shape(cfg)` or the
accessor of item 16 in the body instead.

### 2. Padded workgroup size computed once
**Where.** `src/launch.jl` `mxu_launch` (121, 127), 244. `src/backend_launch.jl` 420–423.
**Now.** `cld(given, width) * width` is written twice in `mxu_launch`, and `compiler_options`
computes it a third time from `WS` and `Width`.
**Change.**
- Name it `physical` in `mxu_launch`. `compiler_options` reads `mxu_workitems(launch)`.
- `mxu_launch` calls `select_launch` with six positional arguments and keeps only the index type.
  Say so in a comment.
- `launch_workgroupsize` (244) gained `MXULaunch` in its union. No MXU launch reaches it: both
  call sites need a tuned size, and an MXU launch requires an explicit one. Restore `main`'s line.
**Keep.** The `Width` parameter of `MXULaunch`. Nothing reads it afterwards, but the type is
documented: list its removal for the user, do not remove it.

### 3. Backend compiler options for an MXU launch
**Where.** `src/backend_launch.jl` 419–423. `ext/oneAPIExt.jl` 44–47. `test/runtests.jl` 2004–2007.
`draft_pr.md` 373–374.
**Now.** Intel overrides `compiler_options(kernel, launch)` and needs a second, identical method
that names `KA.StaticSize` and the private `KA._Size` only to resolve an ambiguity with core.
Its override also skips core's method, which calls the documented 1-argument hook with the
padded size.
**Change.** Core keeps the only methods. The backend answers one small question.
```julia
compiler_options(obj::Kernel, launch) = compiler_options(obj)   # as now
compiler_options(obj::Kernel, launch::MXULaunch) =
    (; compiler_options(launched(obj, launch))..., mxu_compiler_options(backend(obj), launch)...)
mxu_compiler_options(backend, launch) = (;)
# The kernel as launched: an MXU launch pads a static workgroup size.
launched(obj, launch) = obj
launched(obj::Kernel{B, <:StaticSize, ND}, launch::MXULaunch) where {B, ND <: _Size} =
    construct(backend(obj), StaticSize(mxu_workitems(launch)), ND(), obj.f)
```
Intel defines `KA.mxu_compiler_options(::oneAPIBackend, launch)` once. Add the hook
to `docs/src/implementations.md`.
**Keep.** The path of a launch without `@mxumem`. The two assertions at `test/runtests.jl`
2006–2007 hold unchanged.
**Check first.** Whether oneAPI.jl defines the 1-argument `compiler_options`, as AMDGPU.jl does for
`maxthreads`. If it does, this item changes Intel's options: see B6.

### 4. Default unit width named once
**Where.** `src/mxu_workgroup.jl` 77. `test/mxu_workgroup.jl` 301 and 456.
`examples/tensor_matmul_benchmark.jl` 159.
**Change.** `mxu_default_width(backend) = KI.supports_subgroups(backend) ? KI.sub_group_size(backend) : 32`,
with a comment on the 32. The test's line 456 reuses `subgroup` from line 301.

### 5. `mxu_workgroup_config` does three jobs
**Where.** `src/mxu_workgroup.jl` 69–103.
**Now.** One function validates, selects the instruction with the software fallback and its two
warnings, builds the nested config and estimates registers for a third warning. `inst` is in turn
the backend's answer, a `SoftMXU` type and the unit's config. `tile` is a config type that lacks
its last parameter.
**Change.**
```julia
block = MXUConfig{shape..., TA, TC, width}
native = mxu_instruction(backend, block, Val(items), declarations)
native === nothing && (native = mxu_software_instruction(backend, TA, TC, width, shape[3]))  # throws or warns
native <: MXUConfig || return block{native}()
unit = MXUConfig{mxu_piece_shape(shape[1:2], mxu_shape(native())[1:2], factor)..., shape[3], TA, TC, width, native}
mxu_warn_registers(backend, unit, shape, factor, items)
return block{unit}()
```
**Keep.** Each warning's text, `maxlog`, `_id` and `_group`, and their order. The register estimate
uses `mxu_unit_grid` as the device does.

### 6. `workspace` in `src/macros.jl` holds a module
**Where.** `src/macros.jl` 71 and every `workspace` argument of `transform_gpu!`, `split`,
`split_scopes`, `split_branches`.
**Now.** `workspace = isempty(workspaces) ? nothing : __module__`: the name says workspace, the value
is `nothing` or the module in which MXU names are looked up.
**Change.** Rename it, for example `mxu_module`, with one comment that `nothing` means the kernel
declares no `@mxumem`.

### 7. Macro: MXU code out of the upstream functions
**Where.** `src/macros.jl` 48–74, 139–148, 245–281, 303–350, 385–387, 500.
**Now.** The MXU code sits inline in upstream functions: 23 lines of parsing in `__kernel`,
about 25 lines at the start and end of `transform_gpu!`, which went from 4 to 7 positional
arguments. The branch still has to be rebased onto KernelInterface 0.5, so every line inside an
upstream function is a line to merge again.
**Change.**
- `parse_mxumem!(def, __module__)` finds, checks and removes the declarations and returns `workspaces`.
- `transform_gpu!` calls `mxu_prologue(workspaces)` and `mxu_epilogue(works, label)`. It derives
  what it can from `workspaces` instead of taking it as an argument.
- The loop at 269–281, which binds the defaults that the declaration query needs, becomes a named
  function with one example in its comment (`chained_defaults!` in `test/runtests.jl`). Correct
  the header comment at 245–248 (item 8).
- The condition at 500 becomes a predicate `is_uniform_stmt(stmt)` beside `is_collective_stmt`.
- `__kernel` ends with one `return`: push the marker onto the list.
- `is_mxu_call` lists the four names twice. Keep one tuple of symbols and compare the binding with
  `map(n -> getfield(@__MODULE__, n), MXU_CALLS)`.
**Keep.** Every error message. The symbol test before `kernel_binding`. Lines 527–538, which are
upstream's.

### 8. Comments that contradict the code
| Where | Says | The code |
| --- | --- | --- |
| `src/mxu_fallback.jl` 7 | The loop over K is in `mxu_workgroup.jl`. | `mxu_dot` in `src/mxu_lane.jl` accumulates the K instruction tiles; the user writes the K loop. |
| `src/mxu_workgroup.jl` 37 | `@mxumem` calls `mxu_storage` once per workgroup. | Every work-item runs it at entry. |
| `src/backend_launch.jl` 333–334 | This method rounds the workgroup up. | It reads the padded count; `mxu_launch` rounds. |
| `src/macros.jl` 245–248 | A query does not evaluate defaults on the host. | The declaration query evaluates the defaults it needs. |
| `ext/CUDACoreExt.jl` 3–4 | CUDA has two paths. | Three: `mma.sync`, `tcgen05`, `wgmma`. |

### 9. Changes outside the feature
- `.buildkite/pipeline.yml`: the Metal `test_args` change is not about MXUs. Check upstream `main`;
  if it is not there, tell the user.
- `src/KernelAbstractions.jl`: `include("extras/extras.jl")` moved up and lost its header comment. Keep the comment.
- `examples/tensor_matmul_benchmark.jl` 13–19: a dated note to agents about Max 1550 timings sits in
  a user example. Move it to `brief_hardware_agents.md`.

### 10. Docstrings of the queries name the hidden workspace
**Where.** `src/mxu_workgroup.jl` 109–135, 155–158.
**Now.** The docstrings read `mxu_shape(work)`, `mxu_width(work)`, `mxu_index(work)`, `mxu_count(work)`.
The user never holds a workspace, only areas, and `docs/src/kernels.md` writes `mxu_shape(c)`.
**Change.** Attach the docstrings to the `MXUArea` methods with the signature `mxu_shape(area)`.
The wording inside is `brief_terminology.md`'s.

### 11. Examples: one home for the shape, fewer helpers
**Where.** `examples/tensor_matmul.jl` 8–16, 29. `examples/tensor_matmul_optimized.jl` 10–14, 19, 24, 59, 69.
`examples/tensor_matmul_benchmark.jl` 62–72, 104–129.
**Change.**
- `tensor_matmul.jl` writes 64 five times and 8 or 7 three times. Declare the shape once and read
  it in the kernel with `M, N, K = mxu_shape(c)`. `docs/src/kernels.md` 306–312 shows this file:
  read the text around it again.
- `tensor_matmul_optimized.jl`: the kernel only ever receives a tuple, so `tile_shape` is needed in
  the wrapper only. `tile_axis` is `step_axis` cut to the axis: write it that way. The docstring
  says the kernel takes all four keywords as `Val`; `workgroupsize` is the kernel's static size.
- The three examples call the K loop variable `first_k`, `k` (first index) and `k` (step number). Pick one meaning per name.
- Benchmark: the function `shared_matmul!` and the key `scalar` name the same kernel of
  `performant_matmul.jl`: one name. The 17 samples, 22 trials and 5 warm-ups must agree: name them.
**Keep.** The keywords of `optimized_matmul!`, the benchmark's arguments and every printed label
("Previous KA" is in `draft_pr.md`), the name `step_axis` (`brief_api_confirm.md` uses it), and
what the benchmark measures.

### 12. Hook table matches the code
**Where.** `docs/src/implementations.md` 110–181. No code changes.
**Now.** The table leaves out what the three extensions define:

| Documented | In the code |
| --- | --- |
| `mxu_supports_software` as the precision hook | No extension defines it. CUDA and AMD define `mxu_software_type`, which is not documented. |
| nothing | `mxu_registers`, defined by all three extensions. |
| `mxu_load_c(work, C, i, j)` | SM100 defines the 5-argument form with the old value (item 14). |
| `mxu_operation` gives `(rows, columns, K_step)` | Core never reads the third element. |
| `mxu_instruction(…)` without its answer | A config type (register path, `factor` applies), another type (the backend handles the workspace) or `nothing` (software). |
| a table headed "B200 implementation" | SM90 also defines `mxu_width` on the config, which changes the launch padding, and the loads of A and B. |
| nothing | Extensions read `work.cfg` and `work.storage`. |

**Change.** Each row adds to what a backend may rely on, so each is the user's choice. List them,
then write what the user accepts. Items 3, 14, 18 and 19 change this table again.

### 13. One table for the two axes of a side
**Where.** `src/mxu_workgroup.jl`: `mxu_origin`, `mxu_limits` (188–193), `mxu_resident_fragments` (169),
`mxu_whole_input` (207). `src/mxu_lane.jl` 60–64. `src/mxu_fallback.jl` 32–35.
**Now.** Which two of `(M,N,K)` a side spans (A is M×K, B is K×N, C is M×N) is written in six
places: three `mxu_limits` methods, three `mxu_origin` methods, two ternaries on `S`, and eight
literals `Val((1, 3))`, `Val((3, 2))`, `Val((1, 2))`.
**Change.**
```julia
@inline mxu_axes(::Val{:a}) = (1, 3)
@inline mxu_axes(::Val{:b}) = (3, 2)
@inline mxu_axes(::Val{:c}) = (1, 2)
# The side's two entries of a triple given in (M, N, K) order.
@inline mxu_pick(side, mnk) = ((r, s) = mxu_axes(side); (mnk[r], mnk[s]))
```
| Now | Becomes |
| --- | --- |
| `mxu_limits(work, ::Val{:a}) = shape[1], shape[3]` and two more | `mxu_pick(side, mxu_shape(work))` |
| `mxu_origin(::Val{:a}, i, j) = (i, 1)` and two more | `mxu_pick(side, (i, j, 1))` |
| `R, C = S === :b ? 1 : unit_rows, S === :a ? 1 : unit_cols` | `mxu_pick(side, (unit_rows, unit_cols, 1))` |
| `mxu_shape(native)[S === :a ? 1 : 3]` | `first(mxu_pick(side, mxu_shape(native)))` |
| `Val((1, 3))` and the like passed to `mxu_map_fragments` | `mxu_map_fragments` takes the side and calls `mxu_axes` |

### 14. One load function per level
**Where.** `src/mxu.jl` 89–90. `src/mxu_lane.jl` 60–62, 79. `src/mxu_fallback.jl` 32–34.
`src/mxu_workgroup.jl` 213–220, 225–226. `ext/CUDACoreExt.jl` 323–325, 406, 423–424.
`test/runtests.jl`. `MXU.md` 72, `draft_pr.md` 509 and 517, `docs/src/implementations.md` 175.
**Now.** The side is a `Val` argument and also part of the function name. A load of A goes
`mxu_reload` → `mxu_load_input(op, Val(:a), …)` → `mxu_load_a(op, …)` →
`mxu_load_operand(mxu_operand(op, Val(:a)), …)`: the tag is taken off and put back. Core has 15
methods for this and CUDA 5.
**Change.** Keep two names.
- `mxu_load_input(op, side, X, i, j)`. Default: `mxu_load_operand(mxu_operand(op, side), X, i, j)`.
  A `LaneMXU` method (`@late_inline`) and a `SoftLane` method (`@inline`) map it over the unit's
  instruction tiles with `mxu_map_fragments`, through a closure that fixes the side.
- `mxu_reload(op, side, X, i, j, old)`. Default: `mxu_load_input(op, side, X, i, j)`. Only a backend
  whose value carries state defines it.
- Delete `mxu_load_a`, `mxu_load_b`, `mxu_load_c`, the three forwarding `mxu_load_input` methods
  and `mxu_reload(op, ::Val{:c}, …)`.
- CUDA: SM90's two methods for A and B become one on `side::Union{Val{:a}, Val{:b}}`. SM100's
  5-argument `mxu_load_c` becomes `mxu_reload(work, ::Val{:c}, C, i, j, old)`. SM100's 4-argument
  `mxu_load_c` (323) is never called and would reset the barrier phase if it were: delete it.
**Keep.** Which methods are `@late_inline` and which `@inline`; `src/mxu_fallback.jl` gives the PoCL
timing behind that. `@late_inline` marks by function name, so a rename changes which methods it
marks: check on each device that no call is left.

### 15. `mxu_whole_input` as methods of one arity
**Where.** `src/mxu_workgroup.jl` 149–151, 199–208, 262–269.
**Now.** Six methods with three, four and five arguments hand the call on. Each removes one case:
C, a shared-memory path, software. `mxu_native(op) = op` is never reached. `mxu_load!` then passes
the wrapped region together with a `Bool` that says the same thing, and the callee calls that
`Bool` `whole`.
**Change.** Three-argument methods only.
```julia
@inline mxu_whole_input(work, side, X) = nothing   # C and the shared-memory paths
@inline function mxu_whole_input(work::MXUWorkspace{<:LaneMXU}, side::Union{Val{:a}, Val{:b}}, X)
    unit, _ = mxu_operation(work)
    instruction = mxu_instruction(unit)()
    mxu_reads_whole(instruction) || return nothing
    # the existing divisibility test and the call of `mxu_whole`
end
mxu_reads_whole(::MXUConfig) = true
mxu_reads_whole(::SoftMXU) = false   # software keeps its zero-filling reads
```
Delete both `mxu_native` methods. In `mxu_load_pieces!`, replace the `Bool` by dispatch on the
region: `mxu_inside` for `Union{MXUWhole, MXUDense}`, `(i, j)` otherwise.
**Keep.** The branch `whole === nothing ? … : …` in `mxu_load!`.

### 16. Element type of a side by name
**Where.** `src/mxu_workgroup.jl` 225–228.
**Change.** `mxu_eltype(op, side)` returns `TC` for `Val(:c)` and `TA` otherwise, with a method for
`MXUWorkspace`. `mxu_initial` becomes one method, and `mxu_types(op)[1]`, `[2]` go away.

### 17. C's element count from the layout
**Where.** `src/mxu_lane.jl` 80–84. `src/mxu.jl` 126–134.
**Now.** The store takes the number of C elements per lane from the config's parameters,
`M * N ÷ W`. The load takes it from the layout's register type. `mxu_width` can be overridden,
`W` cannot.
**Change.** `sizeof(layout.registers) ÷ sizeof(TC)` in the store.

### 18. `MXUColumn` holds a column or a function
**Where.** `src/mxu.jl` 164–172, 179–183, 193–204. `ext/oneAPIExt.jl` 24–26. `ext/CUDACoreExt.jl` 77, 88.
`test/runtests.jl`. `docs/src/implementations.md` 149–153, `draft_pr.md` 327,
`brief_hardware_agents.md` 174 and 179.
**Now.** The field `col` is a column number in one form and a position function in the other, and
methods tell them apart with `MXUColumn{<:Function}`. `layout.position.col * D.stride` (182) is
valid for the first form only.
**Change.** Two callable types: `MXUColumn(col)`, one run of consecutive rows in column `col`, and
for example `MXUColumnRuns(position)`, where each word of the register is one run. Dispatch on the
type instead of `{<:Function}`.

### 19. `mxu_instruction` is a hook and an accessor
**Where.** `src/mxu.jl` 14, 28. `src/mxu_workgroup.jl` 69, 79. `ext/CUDACoreExt.jl` 159.
`examples/tensor_matmul_benchmark.jl` 161. `test/runtests.jl` 2008–2012, `test/mxu_workgroup.jl` 434.
`docs/src/implementations.md` 118 and 171, `draft_pr.md` 501.
**Now.** `mxu_instruction(cfg)` reads a type parameter. `mxu_instruction(backend, tile, items,
declarations)` is the backend's choice of instruction at launch. The hook takes `Val(items)`,
but its only method uses the number as a number. `declarations` is a tuple of declarations in
the launch and their count here; its default of 1 serves tests only. A test passes `…, 256, 9)`.
**Change.** Give the hook its own name, for example `mxu_select_instruction`. Pass `items` as an
`Integer`. In `mxu_workgroup_config`, make `items` and the count keywords and call the count
`ndeclarations`. Say in the hook's documentation that `items` is the requested count, before padding.
**Keep.** Which count the hook receives.

### 20. CUDA instruction selection as a list of cases
**Where.** `ext/CUDACoreExt.jl` 107–121, 130–133, 146–152, 159–164.
**Now.** Two ternaries with `nothing` as the "no" answer, `declarations == 1` tested twice, the rule
"K in steps of 16 up to 128" written in `sm100_depth` and in `sm90_mma`, the 128 work-item minimum
outside for SM100 and inside for SM90. `sm100_depth` returns its own argument `K` to say yes, so
the `Depth` parameter of `SM100MMA` and `SM90MMA` always equals the config's `K`. The work-items
are called `T`.
**Change.** First step:
```julia
panel_depth(K) = iszero(K % 16) && K <= 128
if declarations == 1 && panel_depth(K)
    supports_tcgen05() && sm100_shape(M, N, items) && return SM100MMA{K}
    wgmma = supports_wgmma() ? sm90_mma(M, N, K, items) : nothing
    wgmma === nothing || return wgmma
end
return KA.mxu_register_instruction(b, tile)
```
`sm100_shape` is a `Bool` and includes `items >= 128`. Second step, its own commit: drop the `Depth`
parameter and read `K` from the config; about ten signatures change, so it needs `B200` and `H200`.
**Keep.** Which launches select which instruction. `docs/src/kernels.md` 349–357 states it.

### 21. `mma.sync`: device logic out of `@eval`, one name for the grouped shape
**Where.** `ext/CUDACoreExt.jl` 25–43, 48, 70–73, 79–88. `test/mxu_workgroup.jl` 235, 780.
**Change.**
- The `@eval` loop generates the same multi-line `mxu_shapes` body six times around a different
  table. One function takes the table; the generated methods call it.
- Capability 7.5 is tested in `tensor_cores`, again in its call and again in the test. Keep the
  pure name test for the host test and put the capability test in one function of the device.
- `M == 32` stands for "four `m8n8k4` instructions that share B" in `warp_position`,
  `warp_c_position` and the loop. Give that test one name.
**Keep.** The position formulas themselves.

### 22. CUDA file: sections and names
**Where.** `ext/CUDACoreExt.jl`, whole file.
**Now.** The SM100 section holds SM90's types, its selection and the panel code both paths share,
and `mxu_dense`, which the register path needs too. About half of the hook methods are written
`KA.name` and half extend an imported name, so the hooks cannot be found by searching.
**Change.** Four sections: register path (with `mxu_dense` and `mxu_load_vector`), shared panels
and selection, `tcgen05`, `wgmma`. Write `KA.` on every method that extends core, in all three
extensions. Names that say what they are: `SM100Panel` serves SM90 too; `MXU` is the `mma.sync`
config; `geometry` is a unit's block shape; `offset` counts 16-byte vectors; `shared_operand` runs
two barriers and a copy.

### 23. One way to skip per-element bounds checks
**Where.** `src/mxu.jl`: `mxu_load_values`, `mxu_store_c_values!` (66–84), `MXUWhole` (141–146).
`ext/CUDACoreExt.jl`: `full_c` (279–282), SM100's `mxu_load_c` (331) and `mxu_store!` (369).
**Now.** Two mechanisms say "this region is whole, no check per element": the wrapper `MXUWhole`
for A and B on the register path, and a `Val{Full}` argument that only SM100's C uses.
**Change.** Add `mxu_set!(X::MXUWhole, i, j, x)` beside the `mxu_get` method. Remove the `Val{Full}`
argument from both helpers. SM100's load and store pass `MXUWhole(C)` or `C`, branching once the
way `mxu_load!` does before `mxu_load_pieces!`. `MXUWhole` converts and handles other origins, so
the size test alone can decide; confirm that on the device.

### 24. SM100 keeps a constant in shared memory
**Where.** `ext/CUDACoreExt.jl` 220, 229, 325–342. `test/mxu_workgroup.jl` 170 reads `control[1]`.
**Now.** `control` is two shared words used by position: `[1]` the TMEM base, `[2]` the phase. The
phase is written once as 0 and read once at entry; after that it lives in the area's value.
`mxu_load_c` takes `old` apart and returns the same record. `(; base, phase)` is built at three
places and dispatched on as `::NamedTuple`.
**Change.** Start the phase as `UInt32(0)` in `mxu_initial`; `control` becomes one word with a name
that says TMEM base. Return `old`. Give the record a small struct.

### 25. The panel layout rule in one place
**Where.** `ext/CUDACoreExt.jl` 174, 187–195, 201–215, 306–313, 431.
**Now.** "The 16-byte vector of element (i, j)" is written in `panel_index`, in `offset`, in the copy
destination and by hand in SM100's `issue_mma!`, where SM90 calls `offset`. `16 ÷ sizeof(…)` is
computed three times. The constructor takes three positional integers, and the descriptor version
is passed as a literal `1` or `0`.
**Change.** `issue_mma!` takes the panels and calls `offset` as SM90 does. One function gives the
elements per vector. The version comes from the config by dispatch; `leading` and `outer` are keywords.

### 26. `mxu_muladd` for `wgmma` is not the hook
**Where.** `ext/CUDACoreExt.jl` 387–402, 426–434.
**Now.** The documented `mxu_muladd(cfg, a, b, c)` takes fragments and returns the result. The
`WGMMA` method takes two descriptors, is asynchronous and is valid only between `wgmma_fence` and
`wgmma_wait`. Its config argument repeats what the type of `c` selects.
**Change.** Name it like its siblings, for example `wgmma_mma(a, b, c)`. Name the two constraint
strings once before the `@eval`.

### 27. Intel: names and the 16 lanes
**Where.** `ext/oneAPIExt.jl` 18–47. `test/mxu_workgroup.jl` 300.
**Change.** `width(launch)` returns compiler options and `shapes()` is also used as "has `dpas`":
names that say so. The 16 lanes of `dpas` are written at 24 and 45: one constant.

### 28. Tests: positional flags and repeated loops
**Where.** `test/mxu_workgroup.jl` 29–95, 97, 363–371.
**Change.** `workgroup_mxu_seed_store!` takes three positional `Bool`s (`twice`, `publish`,
`reload`); call sites read `false, true, true`. Use one `Val` with a name per case. In
`workgroup_mxu_tiles!` the loop `for e in first:width:length(x)` appears six times: one helper.
Do this last, and only with a full suite run on a GPU.

## Behaviour changes

These change what a user or a device sees. Do not make them: tell the user.

| # | Where | Finding | Status |
| --- | --- | --- | --- |
| B1 | `src/mxu_workgroup.jl` 257–263, `src/macros.jl` 332–334 | `@kernel inbounds=true` puts every `mxu_load!` inside `@inbounds`, so a short region of A or B at an edge is read as if it had the declared size: past the region, and into C when K is short. The docs describe this for an explicit `@inbounds` only, and no test combines the two. | checked by reading, not run |
| B2 | `examples/tensor_matmul_benchmark.jl` 160–177 | The benchmark asks which path a `(64, 64, 64)` declaration takes, but `tiled_muladd!` declares `(64, 64, 8)`. On an `sm_100a/f` or `sm_90a` target the row is labelled `workgroup` while the kernel runs `mma.sync`, and the best-factor row is skipped. | checked by reading, not run |
| B3 | `ext/CUDACoreExt.jl` 143–152 | `sm90_mma` counts blocks of C against warpgroups, while core assigns with `mxu_unit_grid`. At `(M, N, work-items) = (128, 256, 384)` one warpgroup gets both blocks and two get none, against the comment and `docs/src/kernels.md` 353–355. A test with core's grid would decide: both block counts of `KA.mxu_unit_grid(M ÷ 64, N ÷ columns, cld(items, 128))` are 1. | arithmetic checked, not run |
| B4 | `ext/oneAPIExt.jl` 43–45 | `mxu_registers` answers 256 when the option exists, but only launches of up to 512 work-items get 256. A larger launch is warned against the wrong count. | checked by reading, not run |
| B5 | `src/mxu.jl` 174–183, 194–195 | For `MXUColumn(col)` on dense memory that is not 4-byte aligned, `mxu_whole` returns `nothing` and the load keeps checked reads. The comments at 137–138 and `src/mxu_workgroup.jl` 195–198 promise `MXUWhole`. Returning `MXUWhole(X)` removes the checks there, which widens B1. | checked by reading, not run |
| B6 | `ext/oneAPIExt.jl` 46–47 | An MXU launch on Intel replaces whatever oneAPI.jl's 1-argument `compiler_options` returns. Item 3 would merge them. | not verified, oneAPI.jl is not installed here |
| B7 | `ext/CUDACoreExt.jl` 130–133, 147 | SM90 limits the panels to 48 KiB; SM100 has no such test and accepts 128×256 at K = 128, which is 96 KiB. | not verified |
| B8 | `ext/oneAPIExt.jl` 22, 24 | The unit width comes from `KI.sub_group_size`, the layouts assume a multiple of 16, and nothing checks it. | not verified |

## For the user, not for you

Do not change these. They are design decisions.

| Topic | What the review found |
| --- | --- |
| `@late_inline` | `src/gpucompiler_ext.jl` redefines `GPUCompiler.optimize!` for every GPU target and finds functions by name, so it marks every method of a marked name, the user's `mxu_store!(C, c)` included. `@late_inline KA.f(…)` fails with a `MethodError`. It restates `opt_level = 2`. If GPUCompiler changes the signature or the naming, it stops working without a message, and no test checks that no call is left. |
| `@uniform` | It has two contracts: source order in a kernel with `@mxumem`, hoisted elsewhere. |
| `has_mxu_declarations` | The type `MXUDeclarations` marks a kernel and an instance queries a method. For a forwarding callable the answer depends on inference (`Base.promote_op`), and an inconclusive answer launches an MXU kernel as an ordinary one. Testing `!== Union{}` would fail in the safe direction. |
| `MXUConfig` | One type for the block tile, a unit's block of instruction tiles and the instruction. `TA`, `TC` and `Width` repeat at each level. |
| Shared-memory paths | `mxu_operation` returns the workspace itself, so SM100 and SM90 define about 15 hooks and read private fields, where a register backend defines 3. |
| Size of the CUDA extension | `ext/CUDACoreExt.jl` is 436 lines of device code, where each extension on `main` was about 8 lines. Whether it stays in KA or moves to the backend package is open. |
| Physical workgroup size | Users write `mxu_width(c) * mxu_count(c)` for it in the example, the tests and the guide. |
| `mxu_store!` | The user's `mxu_store!(C, c)` and the hook `mxu_store!(op, C, i, j, c)` share a name. |
| Launch path | An MXU launch converts the arguments twice and plans its declarations on every launch. |
| `mxu_dimension_error` | Core decides from `work.storage` whether to run a barrier after the release, which is a fact of B200. |
| Hook changes | Items 3, 12, 14, 18 and 19, the `Width` parameter of item 2 and the third element of `mxu_operation`. |

## Names for `brief_terminology.md`

These are renames, so they belong there. Add them as rows.

| Where | Name | Two meanings |
| --- | --- | --- |
| `src/mxu.jl` 131, `src/mxu_lane.jl` 82 | `position` | A zero-based offset in `MXURegisterLayout`, a one-based absolute position as the argument of `mxu_load_values`. |
| `src/mxu_lane.jl` 54 | `MXUTileView.i`, `.j` | Zero-based offsets beside one-based `i, j` arguments. |
| `src/mxu.jl` 182, 187 | `MXUDense` | X's memory from `mxu_dense`, and that memory moved to the lane's column from `mxu_whole`. The load at 187 must know the column is already added. |
| `src/macros.jl` 354–355, `src/mxu_workgroup.jl` 216–217 | "Blackwell tensor memory", "B200's barrier phase" | Core comments that name one backend's mechanism. |

## Leave alone

- The `Scratchpad` calls stay in the macro expansion: the allocation lives in the function that contains it (`src/private.jl`).
- The forwarders must not evaluate every default on the host: `workgroup_mxu_order!` has a device-only default, and upstream's `const_seen_default!` test fails if one runs.
- `kernel_binding` stays: `MXUOverloads` in `test/runtests.jl` has its own `mxu_load!`.
- `mxu_load_operand(dest::AbstractMatrix, …)` stays: it is the documented default for a backend's shared operand.
- `@generated mxu_dot`, `Base.@constprop :none`, `mxu_gcd`, the `ld.global.b32` load, `warp_mma` and the listed `wgmma` registers each state their reason.
- `mxu_resident_fragments` and its five-argument callback: the `ntuple` with constant indices is tuned for registers and compile time.
- The register-layout formulas (`warp_position` and the like). The host tests check them.
- `ext/AMDGPUExt.jl`: it is the model. One row gives shape, layout and multiply, and it reads no private field.

## API check

Each item was compared with what the branch offers to others at `96bde4a`:

| Compared with | Names |
| --- | --- |
| Exported and `public` | `@mxumem`, `MXUArea`, `mxu_load!`, `mxu_muladd!`, `mxu_store!`, `mxu_synchronize`, `mxu_shape`, `mxu_width`, `mxu_index`, `mxu_count` |
| `docs/src/api.md` | those, and `MXULaunch`, `SoftMXU`, `mxu_supports_software`, `mxu_get`, `mxu_set!`, `compiler_options`, `launch_workgroupsize` |
| `docs/src/implementations.md` | the hooks of item 12 |
| `docs/src/kernels.md` | the calls, the warnings, the `@inbounds` rule, which launches select `tcgen05` and `wgmma` |
| Examples | `optimized_matmul!` and its keywords, the benchmark's arguments and labels |
| Installed backend packages | CUDA.jl, CUDACore, AMDGPU.jl, GPUArrays, AcceleratedKernels: none uses a name an item changes. oneAPI.jl is not installed here. |

Result:

| API | Items |
| --- | --- |
| `none` | 1, 2, 4–9, 13, 15–17, 20–28 |
| `user docs` | 10, 11 |
| `backend hook` | 3, 12, 14, 18, 19 |

No item changes an exported or `public` name, its signature, a result, a warning or an error.
This was checked by reading; the suite on each device is the proof.
