# Requested API change: three work areas, loaded by the user

Implemented on 2026-12-19 as `a, b, c = @mxumem (TA, TC) (M, N, K)` with `mxu_load!`,
`mxu_muladd!(c, a, b)`, `mxu_store!(C, c)` and `mxu_synchronize`. K is the step the user declares.
The one-call form is removed. [Kernel guide](docs/src/kernels.md)

## Request

1. The user allocates with `@mxumem`: three work areas, one each for A, B and C.
2. The user puts A in, puts B in and puts C in. Each is its own call.
3. The user calculates, then stores C back.
4. No call allocates or releases anything. Only `@mxumem` does.
5. A name ends in `!` only if the call writes into one of its arguments.

A sketch of the kernel. The names and the `@mxumem` syntax are open:

```julia
@kernel function accumulate_tile!(C, @Const(A), @Const(B))
    a = @mxumem Float16 (64, 64)             # work area for A, M×K
    b = @mxumem Float16 (64, 64)             # work area for B, K×N
    c = @mxumem Float32 (64, 64)             # work area for C, M×N
    @uniform begin
        mxu_load!(c, C)                      # put C in
        for k in 1:64:size(A, 2)
            ks = k:min(k + 63, size(A, 2))
            mxu_load!(a, view(A, :, ks))     # put A in
            mxu_load!(b, view(B, ks, :))     # put B in
            mxu_muladd!(c, a, b)             # calculate: c += a * b
        end
        mxu_store!(C, c)                     # store back
    end
end
```

## Today

`work = @mxumem (TA, TC) (M, N, K)` declares one workspace for the whole product.

| Call | What it does |
| --- | --- |
| `acc = mxu_load_c(work, C)` | puts C in and returns the accumulator |
| `acc = mxu_muladd(work, A, B, acc)` | takes regions of A and B, loads them inside the call one instruction at a time, and multiplies |
| `mxu_store!(work, C, acc)` | stores C back |
| `mxu_muladd!(work, C, A, B)` | the three calls in one, for a single pair of A and B |

- The user cannot load A or B. `mxu_load_a` and `mxu_load_b` exist per instruction and are
  internal: `mxu_accumulate` calls them once per K step.
- Allocation already follows the request. B200 reserves tensor memory and two shared panels in
  `mxu_storage` at workgroup entry and releases them in `mxu_release` at exit. The other
  devices reserve nothing.

[Core](src/mxu_workgroup.jl) · [Loads and layouts](src/mxu.jl) · [Lane schedule](src/mxu_lane.jl) · [CUDA adapter](ext/CUDACoreExt.jl) · [Intel adapter](ext/oneAPIExt.jl) · [AMD adapter](ext/AMDGPUExt.jl) · [Guidelines](MXU.md)

## Decide first

- **A work area in registers is a value.** Julia cannot change it in place, which is why
  `mxu_load_c` and `mxu_muladd` return the accumulator today. Either the calls return the new
  area, as in `c = mxu_muladd(c, a, b)`, or the kernel macro rewrites the names that `@mxumem`
  declared. On B200 the areas are memory and can be written in place.
- **Size of a loaded A or B.** The declared tile is larger than one instruction, so a loaded
  A or B holds the pieces of every K step instead of one step at a time. Count the registers
  per lane on each device and check for spills. The Max 1550 has 128.
- **`@mxumem` syntax.** Three declarations, or one that returns three areas. The backend still
  needs all three shapes and the workgroup size before it compiles the kernel.
- **The one-call form.** Keep `mxu_muladd!(work, C, A, B)`, rename it or drop it.

## Keep

Zero-filled short inputs, only valid C stored, an empty K that changes nothing, the vector
loads of whole blocks, padded workgroups, the software path, and `factor`.

## Change

Core, the three adapters, [the suite](test/mxu_workgroup.jl), the four `examples/tensor_matmul*.jl`,
[the kernel guide](docs/src/kernels.md), [the backend hooks](docs/src/implementations.md) and
[the PR draft](draft_pr.md).

## Verify

- The suite and the package tests pass on CPU and on every device of the
  [PR draft's hardware table](draft_pr.md#hardware-and-testing).
- The public kernel still emits the native instruction on each device, with no new spills.
- Time the [benchmark](examples/tensor_matmul_benchmark.jl) again on each device and report
  every row that got slower than the [current timings](draft_pr.md#performance-results).
- Measure the [impact table](draft_pr.md#impact-on-precompilation-library-size-and-existing-kernels) again.
