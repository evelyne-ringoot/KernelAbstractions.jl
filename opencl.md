# OpenCL, SPIR-V, and PoCL notes

- [codex_opencl_brief.md](#codex-opencl-brief)
- [opencl_issue.md](#opencl-issue)

<a id="codex-opencl-brief"></a>

<!-- BEGIN codex_opencl_brief.md -->
# Where KernelAbstractions uses OpenCL

**KA 0.10 uses OpenCL to run its built-in CPU backend.** In this checkout, `CPU()` is an alias for `POCLBackend()`. PoCL (Portable Computing Language) is the OpenCL implementation that turns kernel code into native CPU work. KA’s portable interface is `KernelInterface`. CUDA, ROCm, Metal, and Intel oneAPI each supply their own compiler and launch methods behind it. The PoCL binary and SPIR-V tools are direct dependencies, so they can appear in a GPU project’s environment even when its kernels run through Metal. [Project dependencies](Project.toml#L22) · [CPU alias](src/KernelAbstractions.jl#L845) · [KA 0.10 release notes](https://github.com/JuliaGPU/KernelAbstractions.jl/releases/tag/v0.10.0) · [KernelInterface](https://juliagpu.github.io/KernelAbstractions.jl/stable/kernelinterface/)

| Backend selection | What runs the kernel |
| --- | --- |
| `get_backend(a)` for an ordinary Julia `Array` | KA’s internal `nanoOpenCL` bindings call the `libpocl` shipped by `pocl_standalone_jll`. KA selects PoCL’s CPU device and creates an OpenCL context on first use. [Library binding](src/pocl/nanoOpenCL.jl#L15) · [Device and context](src/pocl/pocl.jl#L66) |
| `OpenCLBackend()` from OpenCL.jl, for example with a `CLArray` | The separately installed OpenCL.jl package targets the selected OpenCL device and its driver. This route can also select PoCL. [OpenCL.jl backend](https://juliagpu.org/post/2025-01-13-opencl_0.10/) |
| `get_backend(a)` for a native GPU array | The array’s package supplies the backend. For example, an `MtlArray` selects `MetalBackend()` and runs through Metal on the Apple GPU. [Metal.jl’s KA example](https://metal.juliagpu.org/stable/usage/kernelabstractions/) |

## Follow a CPU launch

1. **KA sets up the work.** The caller supplies an `ndrange` and can specify a workgroup size. The shared launcher converts arguments, builds the indexing context, and calls `KI.kernel_function` and `KI.launch`. Inside the kernel, `@index`, `@localmem`, and `@synchronize` ultimately use backend operations. On PoCL these read work-item IDs, allocate workgroup-local storage, and issue an OpenCL workgroup barrier. [Shared launcher](src/backend_launch.jl#L185) · [PoCL device operations](src/pocl/backend.jl#L407)
2. **Julia and PoCL compile the kernel.** GPUCompiler specializes the Julia function for its argument types and emits LLVM IR, then SPIR-V binary. KA feeds those bytes to PoCL through `clCreateProgramWithIL`, builds the program, and looks up the kernel entry point. Compiled results are cached. The input to OpenCL on this path is binary, so the author writes ordinary Julia throughout. [Compilation and linking](src/pocl/compiler/compilation.jl#L274) · [OpenCL bindings](src/pocl/nanoOpenCL.jl#L596)
3. **PoCL turns logical work-items into CPU work.** Its compiler can generate a native function for a whole workgroup, execute work-items in loops, and vectorize across them. A barrier divides the work into phases so a work-item can safely read shared data produced by its neighbors. One CPU thread can therefore execute a group of 64 logical work-items. [PoCL’s workgroup compiler](https://portablecl.org/docs/html/kernel_compiler.html)
4. **KA schedules those workgroups and waits.** The original 0.10 release used PoCL’s worker threads. This checkout normally uses the `cl_pocl_host_kernel` extension to run the compiled groups on Julia’s threads. Small launches can run on the calling task. Kernels ineligible for this path go through an OpenCL command queue and PoCL’s workers. Ordinary Julia arrays are passed as views over their existing storage, and the CPU launch finishes before returning. [Threading change](docs/src/index.md#L221) · [Launch paths](src/pocl/compiler/execution.jl#L184) · [Array adaptation](src/pocl/pocl.jl#L210)

## A check from this checkout

This kernel rotates four values within each workgroup. Reading the neighboring lane’s value exercises both local memory and the barrier.

```julia
using KernelAbstractions

@kernel function rotate_group!(out, @Const(input))
    i = @index(Global, Linear)
    lane = @index(Local, Linear)
    tile = @localmem Int32 (4,)
    tile[lane] = input[i]
    @synchronize()
    out[i] = tile[mod(lane, 4) + 1]
end

a = Int32.(1:8)
b = similar(a)
rotate_group!(get_backend(a), 4)(b, a; ndrange = length(a))
@assert b == Int32[2, 3, 4, 1, 6, 7, 8, 5]
```

I ran this with Julia 1.12.7. The backend reported `POCLBackend`, the platform reported `Portable Computing Language`, and the assertion passed. OpenCL.jl was absent from the process’s loaded modules.

## What this means for MXUs

The draft’s CPU path implements matrix tiles in Julia arithmetic and executes them through PoCL. CPU tests can verify indexing, tile coverage, and numerical results. PoCL implements subgroup communication using workgroup-wide barriers, so code that uses its subgroup operations must keep the whole workgroup in the same collective sequence. Native Metal instruction selection needs a separate Apple GPU test. [Draft software fallback](src/mxu.jl#L231) · [PoCL subgroup behavior](src/pocl/backend.jl#L385)

A future OpenCL GPU adapter could query the device for `cl_khr_cooperative_matrix`, enumerate supported shapes and element types with `clGetDeviceCooperativeMatrixInfoKHR`, and emit the corresponding SPIR-V matrix operations. The driver and compiler would both need to support that extension. [Khronos cooperative-matrix extension](https://www.khronos.org/blog/opencl-cooperative-matrix-extensions-are-here)

<!-- END codex_opencl_brief.md -->

---

<a id="opencl-issue"></a>

<!-- BEGIN opencl_issue.md -->
# Matrix units (MXUs) on OpenCL / SPIR-V / PoCL devices: where things stand

Written for KernelAbstractions.jl maintainers, as background to the tensor-core ("MXU") pull
request. Status as of 7 December 2026. Nothing described here as future work has been built
or run; statements that were not checked against a primary source are marked *unverified*.

## In one paragraph

The MXU pull request lets a portable `@kernel` use a device's matrix-multiply unit: NVIDIA's
tensor cores through CUDA.jl and AMD's WMMA through AMDGPU.jl. On every device that
KernelAbstractions reaches through SPIR-V (the PoCL CPU backend, OpenCL.jl, oneAPI.jl), the
same kernel runs, but in software, even where the hardware has a matrix unit (Intel Arc GPUs,
Xeon CPUs with AMX, Arm CPUs with SME). The reason is not the abstraction. It is that, until
this year, there was no way to say "multiply these two blocks on the matrix unit" in the
SPIR-V that OpenCL accepts. That has changed on paper: OpenCL gained a cooperative-matrix
extension in 2026. This note explains what that extension is, what would still have to be
built in the Julia stack and in the OpenCL runtimes before KernelAbstractions could use it,
and which questions only the maintainers can answer.

## The three names, and how KernelAbstractions uses them

- **OpenCL** is a standard (a specification by the Khronos Group) for running kernels on
  parallel devices. Its model is the one KernelAbstractions exposes: work-items, grouped in
  workgroups, with local memory and barriers. It also has *sub-groups*: the groups of
  work-items that execute together in lock-step, which NVIDIA calls warps.
- **SPIR-V** is the portable binary format in which a compiled kernel is handed to an OpenCL
  (or Vulkan, or Level Zero) driver. It has a core instruction set and optional extensions; a
  driver rejects a module that uses an extension it does not support.
- **PoCL** is one open-source implementation of OpenCL, mainly for CPUs. It receives SPIR-V,
  compiles it with LLVM for the CPU it runs on, and executes the workgroups on a thread pool.
  The work-items of a workgroup are a loop on one thread.

In KernelAbstractions today:

| Device | Package | What the kernel is compiled to |
| --- | --- | --- |
| any CPU | KernelAbstractions' own CPU backend, which is PoCL (bundled) | SPIR-V |
| Intel GPUs | oneAPI.jl (Level Zero) or OpenCL.jl | SPIR-V |
| other devices with an OpenCL driver that takes SPIR-V | OpenCL.jl | SPIR-V |
| NVIDIA GPUs | CUDA.jl | PTX, NVIDIA's own assembly |
| AMD GPUs | AMDGPU.jl | native code through LLVM's AMDGPU back-end |
| Apple GPUs | Metal.jl | AIR, Apple's bitcode |

The last three reach vendor instructions directly, which is how the pull request emits
`mma.sync` and WMMA. The first three can only emit what SPIR-V and the receiving driver
allow.

## What the MXU pull request does on these devices today

A backend opts into hardware MXUs by implementing `mxu_shapes(backend, TA, TC)` (the
instruction shapes of the active device) and five functions (`mxu_load_a`, `mxu_load_b`,
`mxu_fill`, `mxu_muladd`, `mxu_store!`). No SPIR-V-based backend implements them, so
`mxu_config` returns a software configuration there, and the kernel computes the same
result with ordinary arithmetic: correct, tested on PoCL, and without any use of a matrix
unit. Launch, padding of workgroups to whole MXUs, the handling of matrix edges and the
`@uniform` rule are the same code as on CUDA.

Hardware that is left unused because of this:

| Hardware | Matrix unit | Reached through |
| --- | --- | --- |
| Intel Arc and Data Center GPUs | XMX | oneAPI.jl, OpenCL.jl |
| Intel Xeon from Sapphire Rapids | AMX | PoCL |
| Apple M4 and other Arm CPUs with SME | SME | PoCL |

Phone and embedded GPUs are explicitly out of scope of this note and of the pull request.

(Apple's M5 and A19 GPUs also have matrix units, but Metal.jl does not go through OpenCL or
SPIR-V. They are a separate question, see the end.)

## What changed in 2026: `cl_khr_cooperative_matrix`

A *cooperative matrix* is a SPIR-V concept that first existed for Vulkan
(`SPV_KHR_cooperative_matrix`): a small matrix that is held jointly by the work-items of a
scope, with instructions to load it from memory, store it, and multiply-and-add three of
them. The driver decides which work-item holds which element and maps the multiply-add to
the device's matrix unit.

In April 2026 the OpenCL working group announced the OpenCL counterpart,
`cl_khr_cooperative_matrix`, developed with Arm, Intel and Qualcomm. What the sources say:

- It lets an OpenCL implementation accept SPIR-V modules that use
  `SPV_KHR_cooperative_matrix`, with "load, store, and multiply-add operations at the
  sub-group scope".
- It adds a device query, `clGetDeviceCooperativeMatrixInfoKHR`, for the supported matrix
  sizes, component types and saturation behaviour.
- The specification was merged into the OpenCL documentation repository on 1 December 2026
  (OpenCL-Docs #1533), with the remark that remaining issues will be handled in follow-ups.
  It is not final.
- Initial Clang support for the OpenCL C side was merged in autumn 2026; conformance tests
  exist as a pull request.
- Intel has an older vendor extension, `SPV_INTEL_joint_matrix`, which LLVM's SPIR-V back-end
  has supported since December 2024. It is described as adding to the Khronos extension
  (checked load and store, element coordinates, more interpretations of the multiply-add).

What the sources do not say: which drivers implement the OpenCL extension today; anything
about NVIDIA, AMD or PoCL; whether CPUs are intended targets. A search of PoCL's public
issues and pull requests for "cooperative matrix", "joint_matrix", "AMX" and "SME" on
7 December 2026 returned nothing.

## Why this fits the MXU abstraction

| MXU abstraction | Cooperative matrix |
| --- | --- |
| an MXU is a sub-group of `mxu_width(cfg)` work-items | the scope of a cooperative matrix is the sub-group |
| MXU calls must be in `@uniform` statements, executed by every work-item of the MXU | the instructions must be executed by every member of the scope |
| `mxu_load_a`, `mxu_load_b`, `mxu_fill`, `mxu_muladd`, `mxu_store!` | load, constant, multiply-add, store |
| `mxu_shapes(backend, TA, TC)`, per active device | `clGetDeviceCooperativeMatrixInfoKHR` |
| blocks larger than one instruction (`factor`) are composed from several | unchanged: composition happens above the backend functions |

So a SPIR-V-based backend would need the same kind of glue as the NVIDIA and AMD extensions
(roughly 40 to 60 lines), and user kernels would not change.

This also covers CPUs, and more simply than it first seems. On PoCL the work-items of a
sub-group are loop iterations on one thread. A runtime that sees a cooperative-matrix
instruction does not need the work-items to cooperate: it can execute the instruction once
for the sub-group, on that thread, with AMX or SME, or with plain loops on a CPU that has
neither. KernelAbstractions would emit the same instructions for every device, and an MXU
would stay a sub-group; no CPU-specific design is needed on the Julia side.

## What is missing, layer by layer

**1. Julia cannot hold an opaque matrix value.** This is the main technical problem.
On NVIDIA and AMD, the part of a block that a thread holds is ordinary data (a few register
values), which Julia represents as a tuple and passes between `mxu_load_a`, `mxu_muladd` and
`mxu_store!`. A cooperative matrix is an opaque SPIR-V value: it has no bytes that Julia can
see, cannot be stored in a struct or tuple, and cannot be converted to or from numbers. In
LLVM it is a target extension type. The kernel has to carry such a value from the load,
through the loop over `k`, to the store. Three routes, in rising cost:

- keep the matrix in a stack slot of the opaque type and let Julia hold only a pointer to
  it; every operation loads from and stores to the slot. Smallest, and it relies on the
  optimizer removing the slot traffic and on SPIR-V allowing such a variable (*unverified*);
- a placeholder Julia type that a pass in GPUCompiler.jl rewrites to the opaque type before
  SPIR-V is generated;
- general support for opaque types in the GPU compiler stack.

Target extension types need LLVM 16 or later, so this excludes Julia 1.10 (*unverified in
detail*).

**2. Declaring the operations.** SPIRVIntrinsics.jl declares OpenCL built-ins as Julia
functions that become specially named calls. The matrix load, store and multiply-add would
be a few more declarations. This part is small.

**3. Generating the SPIR-V.** KernelAbstractions uses LLVM's SPIR-V back-end. It has
supported Intel's extension since December 2024; whether the version that is bundled today
includes it, and whether it emits the Khronos extension, was not checked.

**4. A driver or runtime that accepts it.**
- Intel GPUs: the most likely first target, since Intel co-wrote the extension and has its
  own older one. Which runtime versions accept either through OpenCL or Level Zero was not
  established.
- PoCL (the CPU backend): it would have to advertise the extension, answer the device query,
  understand the new type and instructions when reading SPIR-V, and lower the instructions:
  to plain loops first (correct on every CPU), then to AMX or SME. PoCL reads SPIR-V through
  the `llvm-spirv` translator, which therefore has to handle the extension too. No public
  work on this was found.
- NVIDIA and AMD GPUs are not part of this: they are reached natively through CUDA.jl and
  AMDGPU.jl, which is how the pull request uses their matrix units. Among GPUs, the
  OpenCL / SPIR-V route matters for Intel.

**5. Matrix edges, on the KernelAbstractions side.** The NVIDIA glue has each thread load
its own elements, so a thread can put a zero in its register for an element beyond the
matrix, and matrices of any size work without padding. A cooperative-matrix load reads a
whole block from memory at a pointer with a stride, and the driver owns the layout. A block
that sticks out over the edge of a matrix therefore has to be copied into a zero-filled
buffer of the sub-group first, and loaded from there (and the reverse for a store), unless
the "checked" load and store of Intel's extension do what is needed (*not read yet*). The
pull request already has per-MXU shared memory (`mxu_localmem`, `mxu_copyto!`) that such
staging would build on. The open point is who allocates the buffer: today only a kernel
body can allocate local memory, not the five MXU functions. The same staging is needed for
NVIDIA's newer instructions (`wgmma`, `tcgen05`) and for Apple's Metal tensor operations,
so it is worth designing once.

**6. A fixed sub-group width.** An OpenCL driver may choose the sub-group size, and the
last sub-group of a workgroup may be smaller. The kernel has to request a fixed width (on
Intel, `cl_intel_required_subgroup_size`). The open pull request #990 ("KernelInterface
0.5: only guarantee a sub-group width to kernels that request one") is the mechanism for
that. The open pull request #864 ("Add tiles") states that on KernelAbstractions' PoCL
backend sub-group operations are workgroup barriers; whether that matters for an
instruction that the runtime executes once per sub-group is a question for whoever
implements it in PoCL.

## Rough size of the work

| Step | Where | Estimate |
| --- | --- | --- |
| one block multiplied correctly on an Intel Arc GPU, hand-written | outside KernelAbstractions | about a week for someone who knows GPUCompiler.jl, with the hardware |
| declarations of the operations | SPIRVIntrinsics.jl | small |
| carrying the opaque value | GPUCompiler.jl, depending on the route | days to weeks |
| backend glue, device query, tests | oneAPI.jl or OpenCL.jl, KernelAbstractions | about the size of the AMD extension, plus staged edges |
| the extension in PoCL, with lowering to loops, then AMX and SME | PoCL | a project of its own, not started publicly |

These are estimates, not measurements. The first row decides the rest: if the stack-slot
route works and produces clean code, what follows is routine.

## Apple, for completeness

Apple's M5 and A19 GPUs have matrix units ("Neural Accelerators") in each GPU core. They
are reached inside Metal shaders through Metal 4 tensor operations (`matmul2d` of Metal
Performance Primitives, with an execution scope of one SIMD-group or several, on tensors
bound to buffers). This is not an OpenCL or SPIR-V route: Metal.jl compiles Julia to
Apple's AIR bitcode. What `matmul2d` becomes at that level is not documented in what was
read; compiling a few lines of Metal Shading Language with Apple's compiler and inspecting
the bitcode would show it. The operands are in memory there too, so the staged-edge design
of point 5 applies.

## Questions for maintainers

1. Which route for the opaque matrix value would be acceptable in GPUCompiler.jl and
   SPIRVIntrinsics.jl: a stack slot behind a pointer, a placeholder type rewritten by a
   pass, or general opaque-type support?
2. Does the bundled SPIR-V back-end emit `SPV_KHR_cooperative_matrix` or
   `SPV_INTEL_joint_matrix` today, and on which Julia versions could that be relied on?
3. Is there interest in the cooperative-matrix extension on the PoCL side, at least with a
   lowering to plain loops, so that the CPU backend and an OpenCL GPU backend could share
   one glue?
4. Should the buffer for staged edge blocks be allocated by the kernel (as
   `mxu_localmem` does now) or by the launch, on behalf of the MXU functions?
5. How should this relate to #990 (requested sub-group width) and #864 (tiles): is an MXU
   on these backends "a sub-group of a requested width", and should the MXU launch be
   rebuilt on either once merged?

## What was and was not verified

- Run: the software path on PoCL (this laptop's CPU, an Intel Core i7-14650HX without AMX)
  and on an NVIDIA RTX 4060; hardware MXUs on that GPU only.
- Read on 7 December 2026: the Khronos announcement, the conversation of the specification
  pull request, the SPIR-V registry entry, the LLVM commit for Intel's extension, PoCL's
  feature documentation and issue search, Apple's WWDC session and research post.
- Not read: the text of the `cl_khr_cooperative_matrix` specification itself (layouts,
  strides, edge behaviour), Intel's runtime release notes.
- Not built or run: anything on Intel, Arm or Apple hardware; any SPIR-V with matrix
  instructions.

## Sources

- Khronos, "OpenCL Cooperative Matrix Extensions Are Here":
  https://www.khronos.org/blog/opencl-cooperative-matrix-extensions-are-here
- `cl_khr_cooperative_matrix` specification pull request:
  https://github.com/KhronosGroup/OpenCL-Docs/pull/1533
- `SPV_KHR_cooperative_matrix`:
  https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_cooperative_matrix.html
- LLVM, "[SPIR-V] Add SPV_INTEL_joint_matrix extension":
  https://lists.llvm.org/pipermail/llvm-commits/Week-of-Mon-20241202/1517760.html
- LLVM RFC, Clang front-end changes for the OpenCL C extension:
  https://discourse.llvm.org/t/rfc-clang-frontend-changes-for-opencl-c-cooperative-matrix-extension/90148
- Intel, "Programming Intel XMX Using SYCL Joint Matrix Extension":
  https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/current/programming-intel-xmx-using-sycl-joint-matrix.html
- PoCL, supported OpenCL features: https://pocl.sourceforge.net/docs/html/opencl_status.html
- Apple, WWDC26, "Optimize custom machine learning operations with Metal tensors":
  https://developer.apple.com/videos/play/wwdc2026/330/
- Apple Machine Learning Research, "Exploring LLMs with MLX and the Neural Accelerators in
  the M5 GPU": https://machinelearning.apple.com/research/exploring-llms-mlx-m5
- KernelAbstractions.jl pull requests #864 and #990.

<!-- END opencl_issue.md -->

