# Writing kernels

These kernel language constructs are intended to be used inside [`@kernel`](@ref) functions.
They are not valid in ordinary Julia code.

## Constant arguments

Kernel functions allow input arguments to be marked with the [`@Const`](@ref) macro. It informs
the compiler that the memory accessed through that argument will not be written to as part of
the kernel, and that it does not alias any other memory in the kernel. If you are used to CUDA C,
this is similar to `const restrict`.

```jldoctest
using KernelAbstractions

@kernel function saxpy!(a, @Const(X), Y)
    I = @index(Global)
    @inbounds Y[I] = a * X[I] + Y[I]
end

a = 2.0
X = collect(1.0:8.0)
Y = fill(1.0, 8)
backend = CPU()
saxpy!(backend, 8, size(Y))(a, X, Y)
synchronize(backend)
Y

# output

8-element Vector{Float64}:
  3.0
  5.0
  7.0
  9.0
 11.0
 13.0
 15.0
 17.0
```

## Indexing

The [`@index`](@ref) macro returns the index of the current work item. Choose a **granularity**
and an optional **kind**:

| Granularity | Meaning |
|-------------|---------|
| `Global` | Index over the full `ndrange` (use for global memory) |
| `Group` | Index of the current workgroup |
| `Local` | Index within the current workgroup |

| Kind | Result type |
|------|-------------|
| `Linear` (default) | `Int` linear index |
| `Cartesian` | `CartesianIndex` for multi-dimensional `ndrange` |
| `NTuple` | `NTuple` of `Int` indices |

```jldoctest
using KernelAbstractions

@kernel function fill_diagonal!(A, val)
    I = @index(Global, Cartesian)
    if I[1] == I[2]
        @inbounds A[I] = val
    end
end

A = collect(reshape(1.0:16.0, 4, 4))
backend = CPU()
fill_diagonal!(backend, 4, size(A))(A, 42)
synchronize(backend)
A

# output

4×4 Matrix{Float64}:
 42.0   5.0   9.0  13.0
  2.0  42.0  10.0  14.0
  3.0   7.0  42.0  15.0
  4.0   8.0  12.0  42.0
```

```jldoctest
using KernelAbstractions

@kernel function linear_example!(A)
    I = @index(Global, Linear)   # 1, 2, 3, ...
    g = @index(Group, Linear)    # workgroup id
    l = @index(Local, Linear)    # work item within workgroup
    @inbounds A[I] = g + l
end

A = collect(1.0:16.0)
backend = CPU()
linear_example!(backend, 4, size(A))(A)
synchronize(backend)
A

# output

16-element Vector{Float64}:
 2.0
 3.0
 4.0
 5.0
 3.0
 4.0
 5.0
 6.0
 4.0
 5.0
 6.0
 7.0
 5.0
 6.0
 7.0
 8.0
```

Inside a kernel, [`@groupsize`](@ref) and [`@ndrange`](@ref) query the launch configuration:

```jldoctest
using KernelAbstractions

@kernel function scale!(A, factor)
    N = @uniform prod(@groupsize())
    I = @index(Global, Linear)
    lmem = @localmem Float32 (N,)
    i = @index(Local, Linear)
    lmem[i] = factor
    @synchronize()
    @inbounds A[I] = A[I] * lmem[i]
end

A = collect(1.0:16.0)
backend = CPU()
scale!(backend, 8, size(A))(A, 2)
synchronize(backend)
A

# output

16-element Vector{Float64}:
  2.0
  4.0
  6.0
  8.0
 10.0
 12.0
 14.0
 16.0
 18.0
 20.0
 22.0
 24.0
 26.0
 28.0
 30.0
 32.0
```

## Local memory, synchronization, and private memory

[`@localmem`](@ref) declares storage shared by all work items in a workgroup. Only **static**
local memory is supported at the moment: the allocation size must be known at compile time
(for example `@localmem Int (32,)` or `@localmem Int (N,)` where `N = prod(@groupsize())` and
the workgroup size is fixed when the kernel is constructed). Reads and writes must be
separated by [`@synchronize`](@ref) if they are performed by different work items:

```jldoctest
using KernelAbstractions

@kernel function reverse_block!(A)
    I = @index(Global, Linear)
    i = @index(Local, Linear)
    N = @uniform prod(@groupsize())
    buf = @localmem Int (N,)
    buf[i] = i
    @synchronize()
    @inbounds A[I] = buf[N - i + 1]
end

A = collect(1.0:16.0)
backend = CPU()
reverse_block!(backend, 8, size(A))(A)
synchronize(backend)
A

# output

16-element Vector{Float64}:
 8.0
 7.0
 6.0
 5.0
 4.0
 3.0
 2.0
 1.0
 8.0
 7.0
 6.0
 5.0
 4.0
 3.0
 2.0
 1.0
```

[`@private`](@ref) declares per-work-item storage that survives across [`@synchronize`](@ref)
statements, and [`@uniform`](@ref) evaluates an expression outside the work-item scope so it
can be reused across `@synchronize` statements. For scratch storage that does not need to
survive across `@synchronize`, an `MArray` can be used instead.

## [Reductions and scans](@id group_collectives)

[`@groupreduce`](@ref) combines a value from every work-item of the workgroup and returns the
result to all of them. [`@groupscan`](@ref) gives each work-item the result up to itself, in
the order of `@index(Local, Linear)`; it is inclusive by default, and exclusive with
`inclusive = false`. Both take an associative operator and its neutral element, and
`@groupreduce` also needs the operator to be commutative.

```julia
@kernel function group_sums!(out, @Const(x))
    i = @index(Global, Linear)
    s = @groupreduce(+, x[i], zero(eltype(out)); groupsize = 256)
    if @index(Local, Linear) == 1
        out[@index(Group, Linear)] = s
    end
end
```

Like [`@synchronize`](@ref), they are collectives: every work-item of the workgroup has to
reach them, not in a branch or loop that only some of them take, or after an early `return`.
Use them as a statement of their own, optionally assigning the result, as in
`res = @groupreduce(+, val, zero(T))`. Work-items that pad a partial workgroup take part as
well: they contribute the neutral element, without evaluating `val`.

Both go through local memory, whose size has to be known when the kernel is compiled: a
kernel without a static workgroup size passes `groupsize`, a constant upper bound on the
number of work-items per workgroup.

They work on every backend. Where the backend can shuffle the values, `@groupreduce` first
reduces each sub-group, and then combines those results through local memory.
KernelAbstractions picks this automatically. The order in which values are combined can
differ, so floating-point results may vary between backends and launch configurations.

A kernel is either a `@kernel` or a kernel written against
[KernelInterface](@ref kernelinterface), never a mix: don't call KernelInterface's device
functions, such as its sub-group shuffles and votes, in a `@kernel`. They have to be executed
by all work-items of a sub-group, but in a `@kernel` with the default bounds checking, every
statement other than the collectives above only runs on the work-items that are part of the
`ndrange`. Host code can use KernelInterface's queries, e.g. to pick a kernel.

## [Tensor cores (MXUs)](@id mxu)

Some GPUs multiply small matrices in hardware, such as NVIDIA's tensor cores and AMD's WMMA
instructions. The [MXU functions](@ref api_mxu) use that hardware where the device has it,
and compute the same [in software](@ref mxu_software) where it doesn't, so that a kernel
written with them runs on every backend. An MXU (matrix-multiply unit) is
[`mxu_width(cfg)`](@ref KernelAbstractions.mxu_width) consecutive work-items of a workgroup
that hold a block of a matrix together.
[`mxu_muladd`](@ref KernelAbstractions.mxu_muladd) computes `c + a * b` for three blocks:

```jldoctest
using KernelAbstractions
using KernelAbstractions: mxu_config, mxu_shape, mxu_blocks, mxu_fill, mxu_load_a, mxu_load_b,
    mxu_muladd, mxu_store!

# `C = A * B`: the MXUs of the launch share the blocks of `C`
@kernel function matmul!(C, @Const(A), @Const(B), cfg)
    @uniform for (i, j) in mxu_blocks(cfg, C)
        c = mxu_fill(cfg, 0)
        for k in 1:mxu_shape(cfg)[3]:size(A, 2)
            c = mxu_muladd(cfg, mxu_load_a(cfg, A, i, k), mxu_load_b(cfg, B, k, j), c)
        end
        mxu_store!(cfg, C, i, j, c)
    end
end

backend = CPU()
A, B = rand(Float16, 100, 50), rand(Float16, 50, 70)
C = zeros(Float32, 100, 70)
cfg = mxu_config(backend, Float16, Float32)   # multiply `Float16`s into `Float32`s

# any `ndrange` computes all blocks; `mxu_width(cfg)` work-items per block are fastest
matmul!(backend)(C, A, B, cfg; ndrange = length(C))
synchronize(backend)
C ≈ Float32.(A) * Float32.(B)

# output

[ Info: The MXU functions compute in software for `Float16` → `Float32` on `POCLBackend`: its active device reports no matrix instruction for these element types.
true
```

The shortest form of this kernel is one call per block:
[`mxu_muladd!(cfg, C, A, B, i, j)`](@ref KernelAbstractions.mxu_muladd!) is the loop over
`k` above, and adds its product to the block of `C`. The five functions that it is made of
are the lower level, for kernels that do something else with the blocks, such as keeping
them in [shared memory](@ref mxu_shared).

```julia
@kernel function muladd!(C, @Const(A), @Const(B), cfg)
    @uniform for (i, j) in mxu_blocks(cfg, C)
        mxu_muladd!(cfg, C, A, B, i, j)   # this block of `C` += its rows of `A` * its columns of `B`
    end
end
```

- Create the configuration on the host with
  [`mxu_config(backend, TA, TC)`](@ref KernelAbstractions.mxu_config) and pass it to the
  kernel as an argument: with the instructions of the device for these types, else in
  software.
- Don't hardcode the block shape: [`mxu_shape(cfg)`](@ref KernelAbstractions.mxu_shape) is
  `(M, N, K)`, for an `M×K` block of `A`, a `K×N` block of `B` and an `M×N` block of `C`.
- [`mxu_blocks(cfg, C)`](@ref KernelAbstractions.mxu_blocks) gives each MXU its blocks of
  `C`, as the indices of their first elements. Any non-empty `ndrange` computes all blocks
  (to give the MXUs of a workgroup equally many, the last one of some can lie beyond the
  columns of `C`: nothing of it is stored);
  `mxu_width(cfg)` work-items per block is fastest, as in
  [`examples/tensor_matmul.jl`](https://github.com/JuliaGPU/KernelAbstractions.jl/blob/main/examples/tensor_matmul.jl).
- Matrices needn't consist of whole blocks: elements beyond a matrix are zero when loaded,
  and are not stored.
- Call the MXU functions in [`@uniform`](@ref) statements, with the kernel argument as
  configuration, in a kernel without `unsafe_indices = true`. `@kernel` raises an error
  otherwise. They are only valid inside a kernel: outside of one, they throw.

### [Calling the MXU functions](@id mxu_rules)

All work-items of an MXU have to execute an MXU function together. `@kernel` checks what it
sees: a call outside of a top-level `@uniform` statement, or with anything else than an
argument of the kernel as its configuration, is an error. It cannot see into the functions
that a kernel calls, nor whether all work-items of an MXU reach a call: the control flow
around it and the position of its block have to be the same for all of them, as they are
with `mxu_blocks`, or with anything else that only depends on
[`mxu_index`](@ref KernelAbstractions.mxu_index), the number of the MXU among the
[`mxu_count`](@ref KernelAbstractions.mxu_count) MXUs of the launch. Like every `@uniform`
statement, the calls run before the other statements of the kernel, wherever they are
written.

A kernel that takes an MXU configuration as an argument is launched in whole MXUs. Whatever
the `ndrange` and the workgroup size, each workgroup is launched as a 1-D one that is padded
to a multiple of the MXU width `W`: a workgroup of `n` work-items holds `cld(n, W)` MXUs,
which the device runs at the same time. A launch that pads the workgroups it was asked
for warns about it, once per kernel and size: ask for a multiple of `mxu_width(cfg)`
work-items, of any shape, to avoid the padding. The other statements of the kernel,
`@index` and `@groupsize` still see the `ndrange` and the workgroups that were given, as
the additional work-items are padding. Only `@uniform` statements run on the padding,
which is why `@kernel` raises an error for MXU functions in a kernel with
`unsafe_indices = true`, all statements of which would. For the same reason, launching a
kernel that was defined with `unsafe_indices = true` with an MXU configuration is an error,
whether or not `@kernel` saw an MXU function in it. Kernels without an MXU
configuration are launched as before. A kernel that also uses [`@groupreduce`](@ref) or
[`@groupscan`](@ref) needs a workgroup size that is a multiple of the MXU width.

### Block shape

By default the blocks have the shape that one instruction of the device multiplies, which is
what the hardware requires: `(16, 8, 16)` on NVIDIA's tensor cores, for example. In software
nothing requires a shape, and it is `(32, 32, 16)`. Blocks of several instructions can be
faster, as these share the operands of the block:
`mxu_config(backend, TA, TC; factor = (2, 4))` makes the blocks 2 instructions high and 4
wide, for which a work-item of an NVIDIA GPU loads 32 elements per 8 instructions rather
than 12 per instruction. Which factor is fastest depends on the device, so
KernelAbstractions doesn't choose one: measure it. Instead of a `factor`, `mxu_config` takes
any other `shape`, which the device multiplies with as many of its instructions as cover it.

### [Shared memory](@id mxu_shared)

The MXU functions take a [`@localmem`](@ref) array like any other matrix, so the blocks can
also be in the shared memory of a workgroup, as in `examples/tensor_matmul_shared.jl`:

````@eval
using Markdown
using KernelAbstractions
path = joinpath(dirname(pathof(KernelAbstractions)), "..", "examples/tensor_matmul_shared.jl")
Markdown.parse("""
```julia
$(read(path, String))
```
""")
````

An MXU decides itself which of its work-items holds which element of a block. So to give it
values that work-items computed, they write them to shared memory, `@synchronize`, and the
MXU loads the block; and back: the MXU stores its block there, and after a `@synchronize`
every work-item reads what it needs.
[`mxu_copyto!`](@ref KernelAbstractions.mxu_copyto!) does the copying between a matrix and
shared memory, every work-item of the MXU a share. The rules:

- A block must not be written to while it is in use: `@synchronize` after writing the
  shared memory, load and multiply, and `@synchronize` once more before writing it again.
- A block has to be complete when it is loaded, and only `@uniform` statements run on the
  work-items that pad a workgroup: write the shared memory in `@uniform` statements.
- All MXUs of a workgroup share its `@localmem` arrays. For each to have its own blocks,
  the arrays above have a third dimension, with a matrix for every MXU of the workgroup,
  and [`mxu_localmem`](@ref KernelAbstractions.mxu_localmem) gives an MXU its own.
  `@localmem` needs their number, `cld(prod(@groupsize()), mxu_width(cfg))`, when the
  kernel is compiled: such a kernel takes a static workgroup size,
  `kernel(backend, workgroupsize)`, and doesn't compile without. A `@localmem` matrix,
  without the third dimension, is for workgroups of one MXU, or for MXUs that all use the
  same block.
- All work-items of a workgroup have to reach the same `@synchronize`s, also those of
  different MXUs: `mxu_blocks` gives the MXUs of a workgroup equally many blocks.

It shows the mechanism rather than a faster way to multiply.

### Hardware

[`mxu_shapes`](@ref KernelAbstractions.mxu_shapes) returns the shapes of the instructions
that the active device has for a pair of element types. Hardware and software can round
differently.

| Elements of `A` and `B` | Elements of `C` | NVIDIA (CUDA.jl), from compute capability | AMD (AMDGPU.jl) |
|:------------------------|:----------------|:-------------------------------------------|:----------------|
| `Float16`               | `Float32`       | 7.0: `(32, 8, 4)`; 7.5: `(16, 8, 8)`; 8.0: `(16, 8, 16)` | RDNA 3, Instinct MI200 and MI300: `(16, 16, 16)` |
| `Float16`               | `Float16`       | 7.0: `(32, 8, 4)`; 7.5: `(16, 8, 8)`; 8.0: `(16, 8, 16)` |                 |
| `BFloat16`              | `Float32`       | 8.0: `(16, 8, 16)`, `(16, 8, 8)`           | RDNA 3, Instinct MI200 and MI300: `(16, 16, 16)` |
| `Float32`               | `Float32`       |                                            | Instinct MI200 and MI300: `(16, 16, 4)` |
| `Float64`               | `Float64`       | 8.0: `(8, 8, 4)`                           |                 |
| `Int8`, `UInt8`         | `Int32`         | 7.5: `(8, 8, 16)`; 8.0: `(16, 8, 32)`, `(16, 8, 16)` |                 |

An NVIDIA device has the shapes up to its compute capability, and the one of the highest is
its default. `(32, 8, 4)` are the four `8×8×4` products that a warp computes with the
instruction of compute capability 7.0, each with its own rows of `A` and `C` and all with
the same block of `B`. Some devices of compute capability 7.5 have no tensor cores, and
nothing but their name tells: those whose name contains `RTX` or `T4` are taken to have
them, and the others (GTX 16xx, T400 to T2000) compute in software.

`BFloat16` is the type of [BFloat16s.jl](https://github.com/JuliaMath/BFloat16s.jl), which
defines its arithmetic. The integer accumulators wrap around like Julia's. On NVIDIA GPUs,
`Float32` matrices are multiplied in software: the instructions that they have for them
(TF32) only use 19 of their 32 bits.

### [In software](@id mxu_software)

For other element types and on other devices the MXU functions compute in software, which
`mxu_config` says once per backend and pair of element types, in an `@info` message of the
group `:mxu_software`. That is
Julia code of KernelAbstractions, compiled into the kernel like the rest of it. It uses no
instruction or library of the device, no shared memory, and nothing that passes between
work-items, such as a sub-group function or a [`@synchronize`](@ref), which is why it runs
on every backend:

- `mxu_load_a` and `mxu_load_b` copy nothing. Their block is a reference to the matrix, and
  the position of the block in it.
- The work-items of an MXU hold the `M×N` block of `C` in their registers, as a grid of
  equal rectangles: one each, of as few elements as it takes to cover the block (`8×4` for
  a block of `32×32` on 32 work-items).
- `mxu_muladd` adds the `K` terms of the product one after the other. For each, a work-item
  reads the `m` elements of `A` and the `n` elements of `B` that its `m×n` rectangle takes,
  converts them to `TA`, and multiplies and accumulates them as `TC`: `m + n` loads for
  `m * n` multiply-adds. It reads them from where the matrices are, which is global memory
  for the arguments of a kernel.
- `mxu_store!` has each work-item store its own elements.

It is a simple implementation rather than a tuned one. In particular, it doesn't stage the
blocks in shared memory: a function can neither allocate a [`@localmem`](@ref) nor place
the `@synchronize` that its use takes, but a kernel can, as described above.

## Launching kernels

Construct a kernel by calling the kernel function on a backend and optional static sizes, then
launch it with `ndrange`:

```julia
# dynamic sizes — supply ndrange (and optionally workgroupsize) at launch
kernel = my_kernel(backend)
kernel(A, ndrange=size(A))

# static workgroup size
kernel = my_kernel(backend, 256)
kernel(A, ndrange=size(A))

# static workgroup size and ndrange — fewer runtime checks, specialized per size
kernel = my_kernel(backend, 32, size(A))
kernel(A)
```

### Index ranges

Each entry of `ndrange` is either an extent (indices `1:n`) or a range of indices, so a kernel
can iterate over a region whose indices do not start at 1. `ndrange` can also be given as a
single range or as a `CartesianIndices`:

```julia
# static ndrange over the indices -2:N+3 along x and 0:M+1 along y
kernel = my_kernel(backend, (16, 16), (-2:N+3, 0:M+1))
kernel(A)

# dynamic ndrange
kernel = my_kernel(backend, (16, 16))
kernel(A, ndrange=(-2:N+3, 0:M+1))
kernel(A, ndrange=CartesianIndices(A))   # e.g. for an OffsetArray
```

Inside the kernel `@index(Global, Cartesian)` and `@index(Global, NTuple)` return the shifted
indices, `@index(Global, Linear)` counts the indices of the region from 1 in column-major order,
and `@ndrange()` returns the extents.

Obtain the backend from an array with [`get_backend`](@ref) and always call [`synchronize`](@ref) before reading results on the host.
See the [Quickstart](@ref) for a full walkthrough and the Examples section of the manual for larger patterns.

## Loops without a kernel

A kernel whose body is a loop over the indices of an array needs none of the kernel language
beyond the index itself. [`foreach_index`](@ref) launches such a loop directly, with one work item
per index of `eachindex(y, x)`:

```julia
function scale!(y, x)
    foreach_index(y, x) do i
        @inbounds y[i] = 2 * x[i] + 1
    end
    return y
end
```

The body is an ordinary Julia function, and it receives the index a `for i in eachindex(y, x)`
loop would: a linear index if the arrays have `IndexLinear` style, a `CartesianIndex` otherwise.
Passing every array the body indexes makes sure the index is valid for each, and that they all
live on the same backend. The launch is asynchronous like any other, and bounds checks are not
elided.

To loop over other indices than those of an array, give the backend and the index space, a range
or a `CartesianIndices` like an `ndrange`. The body then receives these indices as they are,
e.g. those of the interior of a matrix:

```julia
function smooth!(B, A)
    interior = CartesianIndices((2:size(A, 1)-1, 2:size(A, 2)-1))
    foreach_index(get_backend(A), interior) do I
        i, j = Tuple(I)
        @inbounds B[I] = (A[i-1, j] + A[i+1, j] + A[i, j-1] + A[i, j+1]) / 4
    end
    return B
end
```

Because the body becomes a kernel, every value it captures must have a known type — which is why
the examples wrap the loop in a function, and why the body must not assign to a captured variable.
Write the kernel out with [`@kernel`](@ref) when it needs more than an index: workgroup-level
indices, local memory, or synchronization.
