# [Notes for backend implementations](@id implementations_notes)

The [KernelInterface](@ref kernelinterface) sibling package defines the core interface a backend must implement. A backend must implement a backend type that subtypes `KernelInterface.Backend`. This documentation contains the host and devices side functions that backends can define, as well as whether they are mandatory or not.

## Semantics of `KernelAbstractions.synchronize`

[`KernelAbstractions.synchronize`](@ref) is required to be **cooperative**,
with that we mean it can not block inside an external library, but instead must
implement a cooperative wait that will `yield` the current task and return the
scheduling slice to the Julia runtime.

This is of particular import to allow for overlapping of communication and
computation with MPI, and for [`KernelAbstractions.@spawn`](@ref), whose
trailing `synchronize` would otherwise stall every task scheduled on the same
thread instead of letting independent tasks run concurrently.

## Task-local queues and `KernelAbstractions.@spawn`

Backends **should** give each Julia task its own queue, so that work from different tasks
can execute concurrently. Separate queues do not by themselves order work.

[`KernelAbstractions.@spawn`](@ref) orders it with this protocol:

1. The spawning task calls [`record_event`](@ref KernelAbstractions.record_event).
2. The new task selects its device with [`device!`](@ref KernelAbstractions.device!), then
   calls [`wait_event`](@ref KernelAbstractions.wait_event) before running the user's code.
3. If that code returns normally, the new task calls [`synchronize`](@ref), so that a
   successful `wait(task)` implies its queued work has completed.

The default `record_event` synchronizes and returns `nothing`, for which `wait_event` does
nothing. Backends can return an event instead, so that the spawning task doesn't wait; see
the docstrings of both functions for what that requires. Backends with more than one device
**must** implement [`device`](@ref KernelAbstractions.device),
[`ndevices`](@ref KernelAbstractions.ndevices) and
[`device!`](@ref KernelAbstractions.device!), and `wait_event` **must** accept an event
recorded on another device, since `@spawn backend device=id` records on the spawning task's
device.

[`device!`](@ref KernelAbstractions.device!) **must** only switch the calling task: it must
not change the device of other tasks, nor the one that tasks created afterwards start on.
Which device a fresh task starts on is up to the backend. Native APIs that also set a
default for new tasks, like `CUDA.device!`, therefore can't implement `device!` directly;
use the vendor library's task-local switch instead.

Backends that track which queue last used an array, and wait for that queue before using the
array on another one, **should** skip that wait when the current queue is already ordered
after the array's last use: through an event recorded on the previous queue after that use
and waited for by the current queue, or through a [`synchronize`](@ref) of the previous
queue that completed that use. In particular, they should not wait, on the host or on the
device, for work queued on the previous queue after that event or synchronization. Waits
needed to make memory accessible or to keep it alive still apply, and uses through a pointer
taken before that event or synchronization may be synchronized conservatively. This lets a
spawned task use arrays it shares with its parent while the parent keeps queuing work, which
is also why [`synchronize`](@ref) **must not** wait for work on other queues that the
current queue is not ordered after.


## Moving data with `adapt`

KernelAbstractions extends [Adapt.jl](https://github.com/JuliaGPU/Adapt.jl) so
that [`adapt(backend, x)`](@ref Adapt.adapt_storage(::Backend, ::Any)) moves the
arrays in `x` to `backend`, without the caller having to know the backend's
array type. Every backend **must** support this by extending
`Adapt.adapt_storage` for its backend type. The recommended definition delegates
to the backend's array type, so that `adapt(backend, x)` and
`adapt(BackendArray, x)` agree:

```julia
Adapt.adapt_storage(::CUDABackend, x) = adapt(CuArray, x)
```


## Launching `@kernel` kernels

KernelAbstractions launches [`@kernel`](@ref) kernels on any backend that implements
[KernelInterface](@ref kernelinterface): it partitions the `ndrange`, builds the kernel's
hidden context (a `KernelAbstractions.CompilerMetadata`), compiles the kernel with
[`KI.kernel_function`](@ref KernelInterface.kernel_function), tunes the workgroup size, and
launches it with [`KI.launch`](@ref KernelInterface.launch). A backend doesn't implement any
of that itself, but it needs KernelInterface's typed index queries and an N-d
[`KI.launch`](@ref KernelInterface.launch), and it must not override KernelAbstractions' index
functions (see below). [`@private`](@ref) storage is implemented by an overlay in
`GPUCompiler.SHARED_METHOD_TABLE`, so a GPUCompiler-based backend has to include that table:
it should return its method tables from `GPUCompiler.method_tables` rather than override
`GPUCompiler.method_table_view`. It **may** customize the launch through:

- [`KI.launch_configuration`](@ref KernelInterface.launch_configuration): the workgroup size
  used when the kernel has no static or given one. It receives the number of work-items in
  the `ndrange` as `nitems`, e.g. to prefer more workgroups over larger ones.
- [`KernelAbstractions.compiler_options`](@ref): compiler options for a kernel, e.g. a
  register hint derived from its static workgroup size.
- `Adapt.adapt_storage(::KernelAbstractions.ConstAdaptor, x)` for the backend's device
  arrays, which implements [`@Const`](@ref). KernelAbstractions marks `@Const` arguments
  when launching a kernel, and they are constified by the backend's argument conversion,
  on the host. That conversion, by [`KI.argconvert`](@ref KernelInterface.argconvert) as
  well as within [`KI.launch`](@ref KernelInterface.launch), **must** therefore use Adapt.jl
  to recurse into the arguments.

[`@index`](@ref) computes its indices from how a kernel was launched: on a grid with the
shape of the iteration space ([`NDLaunch`](@ref KernelAbstractions.NDLaunch), where the
dimensions past the third share the grid's z-dimension), which doesn't need any divisions
for the ids of the work-items, or on a 1-D grid
([`LinearLaunch`](@ref KernelAbstractions.LinearLaunch)). Either way it computes in a
narrow index type such as `Int32` when the iteration space fits, which is why the typed
[`KI.get_group_id`](@ref KernelInterface.get_group_id) and
[`KI.get_local_id`](@ref KernelInterface.get_local_id) queries have to compute in that type
too, as KernelInterface specifies. For the same reason, backends **must not** override
`__validindex` or the `__index_*` functions.

Kernels with [`@mxumem`](@ref) use a linear [`MXULaunch`](@ref KernelAbstractions.MXULaunch)
and carry their workspaces in the kernel context. KA rounds the hardware workgroup up to
whole subgroups, preserves the logical iteration space and assigns register fragments
within each caller-selected tile. The default implementation uses Julia scalar arithmetic.
A backend's `compiler_options` hook sees the physical, linear workgroup size for
a statically sized MXU kernel.
A backend can specialize `mxu_supports_software` for its scalar precision requirements.

At launch, `mxu_workgroup_config` asks the backend once for `mxu_instruction` using the
precision, shape and workgroup geometry. The default selects a register instruction from
`mxu_shapes`. CUDA prefers `tcgen05` for eligible B200 launches and `wgmma` for eligible
Hopper (`sm_90a`) launches, and otherwise tries warp MMA. Returning `nothing` selects software when the precision supports it.

An existing KA backend inherits software execution for supported scalar types.
To add a native register instruction, supply three kinds of method. Device methods
dispatch on `cfg::MXUConfig{M,N,K,TA,TC,Width,Backend}`.

| Method | What the backend supplies |
| --- | --- |
| `mxu_shapes(backend, TA, TC)` | Supported native `(M,N,K)` shapes in preference order, or `()`. |
| `mxu_operand(cfg, side, lane)` | For `side` `Val(:a)` and `Val(:c)`, an `MXURegisterLayout(T, R, position)` giving the native register type `R` that zero-based `lane` holds and the matrix coordinates of its elements of type `T`. |
| `mxu_muladd(cfg, a, b, c)` | The instruction that accumulates the two prepared operands into C and returns the result. |

For zero-based element `e`, `position(e)` gives the zero-based row and column within the
instruction tile. In A the column is the K offset. KA reverses the coordinates for B, zero-fills outside the source view and
packs the gathered bits into `R`. For a native vector word, KA constructs the vector from its
scalar elements so the compiler can retain it in registers. AMD WMMA and MFMA each use one
layout for both operands.
For asymmetric instructions, also define `mxu_operand(cfg, Val(:b), lane)` with the actual
matrix coordinates of B. KA uses the layout of C for both loading and storing, so `R` has the
same bits, in order, as the lane's tuple of C elements. `MXUVec{n, T}` is the vector register type.

A layout depends only on `cfg` and `lane`, so the shared suite checks on the host that the lanes
cover every shape of `mxu_shapes`. KA numbers lanes by local index. Define `mxu_lane(cfg)` to
read the lane from the hardware instead.

For a native instruction, each load of A or B chooses its reads once. When the region has the
declared size and the declared shape splits into whole pieces and instructions, the load reads
without bounds checks; under `@inbounds` the caller vouches for the size. Clipped tiles, short regions and the software path keep the zero-filling reads. A register that holds consecutive rows of one
column can give `MXUColumn(col)` as its position, and a tuple of such registers, each from a
multiple of its length, can give `MXUColumn(position)`. Once `mxu_dense(X)` returns an
`MXUDense` for the backend's device matrix, KA loads each such register with one vector load
from 4-byte aligned operands, and otherwise reads its elements. Intel XMX uses `MXUColumn(col)`
for A and B, NVIDIA's `mma.sync` uses `MXUColumn(position)` for B. A backend can define a method
of `mxu_load_vector(R, pointer)` to read a vector with its own instruction.

An area keeps, for each piece of its unit, the value that the load or `mxu_muladd` returned,
in private storage that `@kernel` allocates. These values must be `isbits`.

The register schedule assigns pieces to consecutive groups of lanes. Different
subgroups can receive different numbers of pieces. An adapter using subgroup
instructions needs the layout and participation guarantees described by
[`KI.supports_linear_subgroups`](@ref KernelInterface.supports_linear_subgroups) and
[`KI.supports_independent_subgroups`](@ref KernelInterface.supports_independent_subgroups).
A target that requires workgroup-wide convergence can implement the whole-workgroup
operation below and issue its instructions in the same order in every subgroup.

A whole-workgroup instruction uses the same area operations. On B200 every warp participates in each step.

| Hook | B200 implementation |
| --- | --- |
| `mxu_instruction(backend, tile, items, declarations)` | Selects an instruction for the precision, tile dimensions, workgroup size and workspace count. |
| `mxu_storage(cfg, Val(items))`, `mxu_release(work)` | Reserve shared A/B panels and tensor memory for C at entry, then release the workspace at exit. |
| `mxu_operation(work)`, `mxu_width`, `mxu_index`, `mxu_count` | Give KA the operation and its `(rows, columns, K_step)`. The whole workgroup owns one output piece. |
| `mxu_operand(work, side)` | Describes the A or B panel and its shared matrix. The matrix's indexing defines the layout for KA's bounded cooperative copy. |
| `mxu_load_c(work, C, i, j)`, `mxu_store!(work, C, i, j, acc)` | Transfer C between the caller's view and tensor memory. The accumulator carries its address and completion phase. |
| `mxu_initial(work, side)`, `mxu_wait(work)` | Name the panels and the reserved TMEM columns as the areas `@mxumem` returns, and wait for the calling work-item's asynchronous copies in `mxu_synchronize`. |
| `mxu_muladd(work, a, b, acc)` | Wait for both prepared operands, issue the native multiply and return the updated accumulator. |

An optional `mxu_load_operand(dest, X, i, j)` can issue an asynchronous copy for eligible
sources. The following multiply must wait for its completion. Every subgroup must reach
workgroup barriers, including subgroups with no output piece.

A backend whose units each keep one native piece of C can pass its instructions, in order of
preference, to `mxu_unit_shape(backend, (M, N, K), items, candidates)`. It returns the shape of
the first that divides the tile, gives each unit at most one piece and, if the backend defines
`mxu_accumulator_registers(backend, threads)`, the 32-bit registers each work-item can give its accumulators,
whose C layout fits them. Without it, the registers are unlimited. CUDA selects `wgmma` this way.

A backend can still implement `(obj::KernelAbstractions.Kernel{MyBackend})(args...; ndrange, workgroupsize)`
to launch kernels itself, e.g. while it is being ported to KernelInterface. That relies on
KernelAbstractions internals: it has to choose the launch with
[`select_launch`](@ref KernelAbstractions.select_launch), pass it to the kernel's context,
and tune the workgroup size with
[`launch_workgroupsize`](@ref KernelAbstractions.launch_workgroupsize), as the generic
launch in `src/backend_launch.jl` does.

Packages that customize the iteration space (with a custom `partition` and `expand`)
don't need to do anything for these launches: the index functions only compute the global
index directly for the iteration spaces KernelAbstractions creates itself, and call
`expand`, `in` and `linear_index` otherwise.

Packages with an `Adapt` rule for `CompilerMetadata` **must** preserve its `launch`, e.g. by
passing `launch = KernelAbstractions.__launch(ctx)` to the constructor. Otherwise the
kernel computes its indices as if it had been launched on a 1-D grid, which gives wrong
results for a kernel launched with an `NDLaunch`.
