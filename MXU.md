# MXU development notes

Each workgroup declares `a, b, c = @mxumem (TA, TC) (M,N,K)` and chooses its input and output
regions. `mxu_load!` puts a region into an area, `mxu_muladd!` adds `a * b` to `c`, and
`mxu_store!` writes C back. `mxu_synchronize` lets the caller overwrite a loaded region.
Each call changes its area in place.
[Kernel guide](docs/src/kernels.md) · [API summary](draft_pr.md#proposal) · [Basic example](examples/tensor_matmul.jl) · [Tunable example](examples/tensor_matmul_optimized.jl) · [Shared C example](examples/tensor_matmul_shared.jl)

## Terms

- **Block tile:** the part of C that one workgroup computes, `(M,N)` of `@mxumem`.
- **Instruction tile:** the C block of one MXU instruction. For example, `mma.sync.m16n8k16` is one
  instruction, executed by one unit of 32 lanes. It computes `C[16×8] += A[16×16] · B[16×8]`, so
  its instruction tile is 16×8.
- **Unit:** the lanes that execute one MXU instruction together (`mxu_index`, `mxu_count`, `mxu_width`).
- **Factor:** `factor=(p,q)` makes a unit take adjacent instruction tiles in p×q blocks. With
  `mma.sync.m16n8k16`, `factor=(2,8)` makes one unit compute 2 instruction tiles down and 8 across,
  a 32×64 block of C.
- **Fragment:** one lane's registers of an instruction tile's A, B or C.
- **Region:** the part of A, B or C that the caller passes to `mxu_load!` or `mxu_store!`.

Code, comments and docs outside a backend say unit, not warp, wavefront or subgroup. Those only
give the number of lanes in a backend's unit. Fragments live in a unit's registers, so only the
instruction tiles one unit computes can reuse them. Don't say piece: write "the unit's instruction
tiles", or "a p×q block of instruction tiles" where the grouping matters. The
[terminology brief](brief_terminology.md) lists where these terms are not used yet.

## Reviewing MXU abstractions

For each type, branch and helper, ask “Is there a simpler way to express the same behavior?”
Look for duplicated decisions across the whole change. AMD’s register adapter is a compact
example of how this library uses dispatch. [AMD adapter](ext/AMDGPUExt.jl)

- The caller owns the matrix regions, the outer K loop and C’s lifetime. KA splits the tile
  and handles bounds. A backend supplies its instruction, layout and any storage or synchronization
  the hardware requires. [Workgroup implementation](src/mxu_workgroup.jl) · [Backend hooks](docs/src/implementations.md)
- Describe supported combinations of precision and shape in small tables when they share a method
  definition. Dispatch to named native operations. Keep register packing and the foreign call together.
- Prefer Julia views and existing backend copy and allocation primitives. Use a `for` loop for side
  effects and `ntuple` to build a fixed-size value. Document a compiler-driven exception beside the code.
- Share a coordinate map when ownership agrees. Register layouts can describe both a row of A and a
  column of B. Loading and storing C can share its map while keeping their transfer directions and fences explicit.
- Match how the instruction consumes its data. A tuple and an LLVM vector can have the same bits
  and compile differently. Building each native vector word directly lets the common loader keep it in registers.
- Check seeded results, clipped tiles, strided or gathered views and independent A/B/C placement.
  Compare instructions, register spills and fastest synchronized warm timings for the full public
  kernel on the same inputs and hardware. An isolated instruction can miss per-element calls in a
  composed fragment. For core changes, also compare precompilation and ordinary kernels with `main`.
  [Tests](test/mxu_workgroup.jl) · [Benchmark](examples/tensor_matmul_benchmark.jl)

### General Julia rules

Name each concept once as a generic function, let types choose the implementation and keep
macros for syntax.

- Define a small vocabulary of functions with a written contract. Implementations are methods.
- Replace `if x isa T` with methods. Ask for a capability through a trait with a safe default
  instead of naming a backend.
- Require a small core, derive defaults from it and make a native fast path one more specific method.
- Put facts known early into type parameters, so the unused branch compiles away.
- Give behaviour a type when someone must dispatch on it, such as a callable struct instead of a closure.
- A macro expands to a plain function call. Generate families of methods with `@eval`. Keep
  `@generated` for answers that depend on a type's structure.
- Test the contract with one suite that takes the implementation as an argument.
- Keep `@inline`, `@noinline` and function barriers apart from the design, with a comment saying why.
- On CUDA and oneAPI, a function that Julia does not inline stays a call: GPUCompiler's LLVM
  pipeline inlines only `alwaysinline` functions, and Julia's `@inline` sets no LLVM attribute.
  Removing `@inline` from MXU code made tuned RTX kernels 2–8× slower. AMDGPU compiles with
  `always_inline=true`, so Julia inlines every call there.
- Keep changes to GPUCompiler or Julia out of this PR: they change every package's kernels. A way
  to let Julia keep a call that LLVM then inlines must be opt-in per function. `@late_inline` marks
  the per-block loads and store (`mxu_load_a`, `mxu_load_b`, `mxu_load_c` and `mxu_store!` for
  `LaneMXU`) and `mxu_load_operand`. The same cut with `Base.@constprop :none` instead was measured
  too, and is the option if `@late_inline` is not adopted; a narrower cut ran 38% slower. Check that no call remains: `call` in PTX, `s_swappc` in AMD ISA, `OpFunctionCall` in
  SPIR-V.
- Compare compile times on one node, in forward and reverse order: they vary up to 4× between nodes.

## Hardware validation and history

Record the revision, device, resource use and timings in the PR draft.
[Hardware validation](brief_hardware_agents.md) · [Validation results](draft_pr.md#hardware-and-testing)

The PR covers the proposed Metal, OpenCL and PoCL adapters. [Future extensions](draft_pr.md#future-extensions)
