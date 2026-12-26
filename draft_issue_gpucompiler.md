# Compile a function once in Julia and inline it later

*Draft for an issue on [GPUCompiler.jl](https://github.com/JuliaGPU/GPUCompiler.jl/issues).*

## Problem

Some kernels call the same small function many times with the same argument types. Julia
inlines each call by copying the function's code into it, and type inference and IR generation
then work on every copy. In the matrix multiply-accumulate (MXU) kernels of a KernelAbstractions.jl
branch, a workgroup tile repeats the same reads and writes for each of its pieces. Some launches
spend minutes in Julia IR, mostly on identical code.

A self-contained example (below, CUDACore and GPUCompiler only) calls a 16-element averaging
function 128 times through `ntuple(Val(128))`. On an RTX PRO 6000, the kernel compiles in 701 ms
with `@inline`, 71% of it in inference and Julia's optimizer. With `@noinline` it compiles in
143 ms, but the call stays in the PTX and the kernel runs 48 times slower.

<details><summary>Example and output</summary>

```julia
# A kernel calls a small function N times with constant indices. Prints the compile time of each
# phase and the run time, with the function inlined (`@inline`) and called (`@noinline`).
using CUDACore, GPUCompiler
const N = 128

struct F{tag} end  # each new tag is a new type, so its kernel compiles from scratch
@inline (::F)(acc, i) = sum(ntuple(j -> 0.0625f0 * acc[mod1(i + j - 1, N)], Val(16)))  # mean of 16
struct G{tag} end
@noinline (::G{tag})(acc, i) where {tag} = F{tag}()(acc, i)  # the same code, called

function kernel(out, f, iters)
    t = threadIdx().x + (blockIdx().x - 1) * blockDim().x
    acc = ntuple(i -> Float32(i * t), Val(N))
    for _ in 1:iters
        acc = let a = acc; ntuple(@inline(i -> f(a, i)), Val(N)) end
    end
    @inbounds out[t] = sum(acc)
    return
end

cfg = CUDACore.compiler_config(device())
job(H; kw...) = CompilerJob(methodinstance(typeof(kernel),
    Tuple{CuDeviceVector{Float32,1}, H{rand(UInt)}, Int}), CompilerConfig(cfg; kw...))
# Each stage compiles up to its output; a phase is the difference to the stage before.
stages = ["inference+opt" => H -> GPUCompiler.code_typed(job(H)),  # Julia IR
    "LLVM IR gen" => H -> GPUCompiler.compile((_, _) -> 0, :llvm, job(H; optimize=false, validate=false)),
    "LLVM opt" => H -> GPUCompiler.compile((_, _) -> 0, :llvm, job(H)),
    "PTX" => H -> GPUCompiler.compile((asm, _) -> asm, :asm, job(H)),
    "ptxas" => H -> CUDACore.compile(job(H))]
for (_, s) in stages, H in (F, G); s(H); end  # compile the compiler

out = CuArray{Float32}(undef, 2^20)
println(rpad("", 10), join(lpad.([first.(stages); "total"; "Julia IR"; "run"], 14)))
for (name, H) in (("@inline", F), ("@noinline", G))
    t = [minimum(_ -> (GC.gc(); @elapsed s(H)), 1:3) for (_, s) in stages]
    k = @cuda launch=false kernel(out, H{0}(), 1000)
    launch() = k(out, H{0}(), 1000; threads=256, blocks=length(out) ÷ 256)
    launch(); CUDACore.synchronize()
    rt = minimum(_ -> CUDACore.@elapsed(launch()), 1:5)
    ms = ["$(round(Int, 1000x)) ms" for x in [diff([0; t]); t[end]]]
    julia = "$(round(Int, 100t[1] / t[end]))%"  # inference and Julia's optimizer
    call = occursin(r"call[^;]*julia_G", last(stages[4])(H)) ? "call to G" : "no call"
    println(rpad(name, 10), join(lpad.([ms; julia; "$(round(1000rt; digits=1)) ms"], 14)), "   ", call)
end
```

RTX PRO 6000 Blackwell Server Edition, Julia 1.13.3, CUDACore 6.6.0, GPUCompiler 2.33.1. Each stage
compiles a new type, after a warm-up; a phase is the difference to the stage before, minimum of 3.
In 3 runs, the Julia IR share was 70–71% and the `@inline` total 701–780 ms.

```
           inference+opt   LLVM IR gen      LLVM opt           PTX         ptxas         total      Julia IR           run
@inline           495 ms         48 ms         38 ms         23 ms         96 ms        701 ms           71%       41.7 ms   no call
@noinline           8 ms         10 ms         37 ms         19 ms         69 ms        143 ms            5%     1990.9 ms   call to G
```

</details>

`@noinline` avoids the copies but leaves real calls in the kernel. On MI250 those kernels ran 1.2
to 80 times slower and used scratch memory. On AMDGPU, which compiles with `always_inline = true`,
Julia inlines every function that is not `@noinline`.

## Inlining later

We tried inlining five such functions later: in LLVM instead of in Julia IR, so that Julia compiles
each of them once. A prototype is in
[`src/gpucompiler_ext.jl`](https://github.com/evelyne-ringoot/KernelAbstractions.jl/blob/er/tensorcores/src/gpucompiler_ext.jl)
on `er/tensorcores`.

On an AMD MI250, this cut the compile time of the slowest kernels from 274–902 s to 78–340 s, and
of the fastest kernels 2 to 4 times. Results were exact, and runtimes stayed within 6% or improved.
On KA's CPU backend, one kernel ran slower because the code inlined in LLVM vectorized worse.

## Precedent

Most compilers that target LLVM already work this way: clang and rustc generate each function once
and leave inlining to LLVM, lowering `always_inline` and `#[inline(always)]` to LLVM `alwaysinline`.
Numba and JAX let the user choose the level: Numba's `inline='always'` inlines in Numba IR and
`forceinline=True` in LLVM ([docs](https://numba.readthedocs.io/en/0.65.0/developer/inlining.html)),
and inlining `lgamma` in XLA instead of while tracing halved JAX's GPU compile time
([jax-ml/jax#41808](https://github.com/jax-ml/jax/pull/41808)). GPUCompiler already does this for
device library functions (`DeviceLibraryMethod(...; always_inline=true)`,
[#1044](https://github.com/JuliaGPU/GPUCompiler.jl/pull/1044)), as does
[Enzyme.jl](https://github.com/EnzymeAD/Enzyme.jl/blob/3824fd69cb82126a5195441e3c4c36fd5fa97a08/src/compiler.jl#L2195-L2306)
for custom rules; this would do the same for ordinary Julia calls.

`DeviceLibraryMethod` doesn't cover this case: a kernel reaches it only by `llvmcall` to a fixed
LLVM name with one concrete signature, listed by the backend's `device_libraries(job)`, while
`mxu_load_a(::LaneMXU, A, i, j)` is an ordinary call specialized per kernel.

## Question

Would a late-inline type idea be viable in GPUCompiler: Julia compiles a function once, and its
calls are inlined later, in LLVM rather than in Julia IR?

This is not a request to change how GPUCompiler inlines by default. It would be opt-in, per
function: only functions marked for it would be inlined later, and every other function would
compile as it does now.
