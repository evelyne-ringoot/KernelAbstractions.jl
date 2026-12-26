# Compile a function once in Julia and inline it later

*Draft for an issue on [GPUCompiler.jl](https://github.com/JuliaGPU/GPUCompiler.jl/issues).*

## Problem

Some kernels call the same small function many times with the same argument types. Julia
inlines each call by copying the function's code into it, and type inference and IR generation
then work on every copy. In the matrix multiply-accumulate (MXU) kernels of a KernelAbstractions.jl
branch, a workgroup tile repeats the same reads and writes for each of its pieces. Some launches
spend minutes in Julia IR, mostly on identical code.

`@noinline` avoids the copies but leaves real calls in the kernel. On MI250 those kernels ran 1.2
to 80 times slower and used scratch memory. On AMDGPU, which compiles with `always_inline = true`,
Julia inlines every function that is not `@noinline`.

## Inlining later

We tried inlining five such functions later: in LLVM instead of in Julia IR, so that Julia compiles
each of them once. A prototype is in
[`src/gpucompiler_ext.jl`](https://github.com/evelyne-ringoot/KernelAbstractions.jl/blob/er/tensorcores/src/gpucompiler_ext.jl)
on `er/tensorcores` (link valid once pushed).

On an AMD MI250, this cut the compile time of the slowest kernels from 274–902 s to 78–340 s, and
of the fastest kernels 2 to 4 times. Results were exact, and runtimes stayed within 6% or improved.
On KA's CPU backend, one kernel ran slower because the code inlined in LLVM vectorized worse.

## Question

Would a late-inline type idea be viable in GPUCompiler: Julia compiles a function once, and its
calls are inlined later, in LLVM rather than in Julia IR?
