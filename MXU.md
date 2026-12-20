# MXU development notes

Each workgroup declares `a, b, c = @mxumem (TA, TC) (M,N,K)` and chooses its input and output
regions. `mxu_load!` puts a region into an area, `mxu_muladd!` adds `a * b` to `c`, and
`mxu_store!` writes C back. `mxu_synchronize` lets the caller overwrite a loaded region.
Each call changes its area in place.
[Kernel guide](docs/src/kernels.md) · [API summary](draft_pr.md#proposal) · [Basic example](examples/tensor_matmul.jl) · [Tunable example](examples/tensor_matmul_optimized.jl) · [Shared C example](examples/tensor_matmul_shared.jl)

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

## Hardware validation and history

Record the revision, device, resource use and timings in the PR draft.
[AMD validation](brief_hardware_agents.md) · [H100 handoff](brief_h100.md) · [Validation results](draft_pr.md#hardware-and-testing)

The subgroup prototype and its measurements are preserved at `6c53d05` on
`er/tensorcores`. The archived briefs record its API alternatives and hardware
research. [API proposals](https://github.com/evelyne-ringoot/KernelAbstractions.jl/blob/6c53d05a0ab50d8a410f06a23dbfe2072fbeb0c8/api_design.md) · [NVIDIA designs and sources](https://github.com/evelyne-ringoot/KernelAbstractions.jl/blob/6c53d05a0ab50d8a410f06a23dbfe2072fbeb0c8/nvidia_design.md) · [Handover and decisions](https://github.com/evelyne-ringoot/KernelAbstractions.jl/blob/6c53d05a0ab50d8a410f06a23dbfe2072fbeb0c8/decisions.md)

The PR covers the proposed Metal, OpenCL and PoCL adapters. [Future extensions](draft_pr.md#future-extensions) · [Archived Metal proposal](https://github.com/evelyne-ringoot/KernelAbstractions.jl/blob/6c53d05a0ab50d8a410f06a23dbfe2072fbeb0c8/metal_integration.md) · [Archived OpenCL research](https://github.com/evelyne-ringoot/KernelAbstractions.jl/blob/6c53d05a0ab50d8a410f06a23dbfe2072fbeb0c8/opencl.md#opencl-issue)
