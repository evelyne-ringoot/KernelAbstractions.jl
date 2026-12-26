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

Use [`@mxumem`](@ref) to declare the types and the **whole workgroup's** tile size
`(M,N,K)`. It returns three work areas: `a` holds an `M×K` block of A, `b` a `K×N` block
of B and `c` an `M×N` block of C. `K` is the depth of A and B that one load holds. The
backend assigns the work inside that tile to its matrix-multiply units (MXUs).

Supply the workgroup size at kernel construction, for example `kernel(backend, (16,16))`,
or at launch with `workgroupsize=(16,16)`. The backend needs this size to choose the
areas before it compiles the kernel. When a declaration uses an optional kernel argument,
its default can depend on an earlier argument or its static type parameter.

Put C in with [`mxu_load!`](@ref KernelAbstractions.mxu_load!), then put in K columns of A
and K rows of B at a time and add their product with
[`mxu_muladd!`](@ref KernelAbstractions.mxu_muladd!). Write C back with
[`mxu_store!`](@ref KernelAbstractions.mxu_store!).

```julia
a, b, c = @mxumem (Float16, Float32) (64, 64, 32)
@uniform begin
    mxu_load!(c, ct)
    for k in 1:32:size(at, 2)
        ks = k:min(k + 31, size(at, 2))
        mxu_load!(a, view(at, :, ks))
        mxu_load!(b, view(bt, ks, :))
        mxu_muladd!(c, a, b)
    end
    mxu_store!(ct, c)
end
```

Here `at` and `bt` have one-based K axes. Import `mxu_load!`, `mxu_muladd!` and `mxu_store!`
from `KernelAbstractions`. Each call changes its area in place. Only `@mxumem` reserves
storage, at workgroup entry, and KA releases it at exit. The regions
can each be global or shared. The runnable `examples/tensor_matmul_optimized.jl` handles
different input axes, partial tiles and multiple workgroups.

On a device without matrix units, each work-item holds its own A and B areas, so a large
`K` makes compilation slow. Declare a small `K` there, such as 4; KA warns above
`K = 8`.

A load reads its region on return, but the region must not change until the whole workgroup
has loaded it. Before overwriting a region that was loaded, for example a shared block
reused for the next step, call [`mxu_synchronize(a, b)`](@ref KernelAbstractions.mxu_synchronize).

The **workgroup tile** covers the whole requested matrix operation. An
**instruction tile** is the matrix shape one native instruction handles. On a
register-based path, each **lane** (a participating thread) holds a **fragment**
of the operand or accumulator for that instruction tile.

````@eval
using Markdown
using KernelAbstractions
path = joinpath(dirname(pathof(KernelAbstractions)), "..", "examples/tensor_matmul.jl")
Markdown.parse("""
```julia
$(read(path, String))
```
""")
````

- All work-items make each call in the same `@uniform` statement with the same views.
  Define the tile coordinates and views there so they are available to every participant.
- In a kernel with work areas, top-level `@uniform` statements execute in source order.
- `A`, `B` and `C` can each be a global or [`@localmem`](@ref) matrix or view. For
  example, the caller can initialize a shared `C`, accumulate successive global tiles
  into it, then copy it out. Use [`@synchronize`](@ref) to publish values written by
  work-items to shared input regions before loading them. The workgroup can read `C` after
  `mxu_store!` returns. Keep the output region disjoint from both inputs.
- Short views describe edges. For input sizes `(m,k)` and `(k,n)`, pass a `C` of
  size `(m,n)`, with `m ≤ M`, `n ≤ N` and `k ≤ K`. Missing input elements contribute
  zero. Only elements of the output view are written. Empty K preserves the initial C.
  A `K` that is not a multiple of the instruction's depth is padded with zeros. Inside
  `@inbounds`, a region of A or B must have the declared size, because `mxu_load!` then reads
  it without checks.
- The types select the input and accumulator precisions. An eligible native instruction
  is preferred. A supported scalar implementation emits one warning per device and type
  pair. An unsupported precision produces a launch-time error.
- The default lets the backend group native instructions. On the lane-based schedule,
  the optional
  `@mxumem (TA, TC) (M, N, K) factor=(p,q)` makes a cooperating unit take adjacent
  instruction tiles in `p×q` blocks. An instruction tile is the C block of one instruction.
  For example, `mma.sync.m16n8k16` is one instruction, executed by one unit of 32 lanes. It
  computes `C[16×8] += A[16×16] · B[16×8]`, so its instruction tile is 16×8. `factor=(2,8)`
  makes one unit compute 2 instruction tiles down and 8 across, a 32×64 block of C. Two such
  blocks cover a `64×64` output. Units take more blocks when needed and share workgroup
  synchronization even if some have none. Each block holds the declared `K`.
  B200's whole-workgroup instruction uses its native grouping for any `factor`.

For any of the three areas, [`mxu_shape(c)`](@ref KernelAbstractions.mxu_shape) returns the
declared whole-workgroup shape. `mxu_width(c)` is the number of work-items taking
part in one cooperating unit. `mxu_index(c)` and `mxu_count(c)` are the 1-based
unit number and number of units **within this workgroup**. On a warp-based NVIDIA
path a `16×16` workgroup has eight units of 32. On a B200 a kernel with one
Float16-to-Float32 declaration of a 64×64 output and at least 128 work-items can use the
native SM100 path, as can 128×128 with 256 work-items and 128×256 with 256 or 384.
`K` has to be a multiple of 16 up to 128: A and B are then shared memory of that depth.
A `16×8` or `16×16` group then acts as one unit. On Hopper (`sm_90a`) the same kind of
kernel can use `wgmma` when `M` is a multiple of 64 and the warpgroups, 128 work-items each,
split the output into one 64×n piece per warpgroup, n a multiple of 8 up to 256. Each
warpgroup is then a unit of 128. An `8×8` group or a kernel with several declarations uses warp register
instructions.

### Workgroup participation

A workgroup executes each tile update collectively. Keep every branch around the call
uniform across the workgroup. An explicit workgroup size is rounded up to a whole
cooperating subgroup if necessary. The ordinary kernel body still sees the requested
logical indices and workgroup size. Inside `@uniform`, every physical work-item
participates. A cooperative copy can use `mxu_width(c) * mxu_count(c)` as its
stride to give every physical lane distinct elements. With `prod(@groupsize())` as the
stride, guard the copy with `@index(Local, Linear) <= prod(@groupsize())` when the group is padded.
Keep the collective itself outside that guard. A kernel with work areas and [`@groupreduce`](@ref)
or [`@groupscan`](@ref) needs a group size divisible by the subgroup width.

To report a data error, let each work-item compute a Boolean `invalid_here` with a
check that returns normally. Before each launch, set one Boolean in `failed` per
workgroup to `false`. At a point every work-item reaches, combine the flags and return together.

```julia
bad = @groupreduce(|, invalid_here, false)
@uniform if bad
    if @index(Local, Linear) == 1
        failed[@index(Group, Linear)] = true
    end
    return
end
```

KA releases the work areas on this return. After `synchronize(backend)`, the host can
inspect `Array(failed)` and raise an exception. Earlier completed updates remain in C.
Code that can throw independently in a single work-item can run in a subsequent kernel
after the work areas have been released.

The global-input, shared-output example in `examples/tensor_matmul_shared.jl` keeps
`C` in [`@localmem`](@ref) across the outer K loop. Operand and output tiles can use
any of the eight combinations of global and shared memory.

### Hardware

Hardware and software can round differently. The following register instructions are
available for the indicated input and accumulator precisions.

| Elements of `A` and `B` | Elements of `C` | NVIDIA (CUDA.jl), from compute capability | AMD (AMDGPU.jl) | Intel (oneAPI.jl) |
|:------------------------|:----------------|:-------------------------------------------|:----------------|:------------------|
| `Float16`               | `Float32`       | 7.0: `(32, 8, 4)`; 7.5: `(16, 8, 8)`; 8.0: `(16, 8, 16)` | RDNA 3, Instinct MI200, MI300 and MI350: `(16, 16, 16)` | Data Center GPU Max: `(8, 32, 16)` |
| `Float16`               | `Float16`       | 7.0: `(32, 8, 4)`; 7.5: `(16, 8, 8)`; 8.0: `(16, 8, 16)` |                 |                   |
| `BFloat16`              | `Float32`       | 8.0: `(16, 8, 16)`, `(16, 8, 8)`           | RDNA 3, Instinct MI200, MI300 and MI350: `(16, 16, 16)` |                   |
| `Float32`               | `Float32`       |                                            | Instinct MI200, MI300 and MI350: `(16, 16, 4)` |                   |
| `Float64`               | `Float64`       | 8.0: `(8, 8, 4)`                           |                 |                   |
| `Int8`, `UInt8`         | `Int32`         | 7.5: `(8, 8, 16)`; 8.0: `(16, 8, 32)`, `(16, 8, 16)` |                 |                   |

An NVIDIA device has the shapes up to its compute capability, and the one of the highest is
its default. `(32, 8, 4)` are the four `8×8×4` products that a warp computes with the
instruction of compute capability 7.0, each with its own rows of `A` and `C` and all with
the same block of `B`. Some devices of compute capability 7.5 have no tensor cores, and
nothing but their name tells: those whose name contains `RTX` or `T4` are taken to have
them, and the others (GTX 16xx, T400 to T2000) compute in software. On Intel, `(8, 32, 16)`
is two sub-groups of 16 lanes that share A, each computing an `(8, 16, 16)` product with
`dpas`.

`BFloat16` is the type of [BFloat16s.jl](https://github.com/JuliaMath/BFloat16s.jl), which
defines its arithmetic. The integer accumulators wrap around like Julia's. On NVIDIA GPUs,
`Float32` matrices are multiplied in software: the instructions that they have for them
(TF32) only use 19 of their 32 bits.

### [In software](@id mxu_software)

When the selected device has no native implementation for a supported precision, each
lane computes its output in Julia. Its areas hold the lane's rows of A, columns of B and
elements of C, converted to the requested precisions. Register-based hardware keeps its
areas in registers. The native B200 path reserves shared memory for A and B and tensor
memory for C at workgroup entry and releases them at exit. No other call allocates.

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
