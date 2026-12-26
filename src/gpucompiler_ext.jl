# What this tries to solve: long kernel compiles spent in Julia IR. Julia inlines a function by
# copying its code into each call and compiling it again there, and an MXU tile repeats the same
# reads for each of its pieces. The idea is to delay that inlining from Julia IR until LLVM: a
# function marked `@late_inline` is compiled once and called, and LLVM inlines the calls before it
# optimizes.
#
# This is a vibe-coded idea that needs to be fixed. It belongs in GPUCompiler, where the marker
# would annotate the method, and the hook would find the functions by their method instead of their
# name.
#
# The file overrides `GPUCompiler.optimize!` for the GPU targets, so it runs for every kernel, but it
# changes only the functions marked `@late_inline`.

import GPUCompiler, LLVM

# The marked functions, by the names GPUCompiler gives them.
const LATE_INLINED = Set{String}()

"""
    @late_inline function f(args...) ... end

Compile `f` once and let LLVM inline its calls in GPU kernels.
"""
macro late_inline(def)
    name = GPUCompiler.safe_name(String(MacroTools.splitdef(def)[:name]))
    return esc(:(push!($(GlobalRef(@__MODULE__, :LATE_INLINED)), $name); @noinline $def))
end

# GPUCompiler names the LLVM function of `f` julia_f_<n>, and julia_f_<n>_<m> for copies.
function late_inlined(f::LLVM.Function)
    m = match(r"^julia_(\w+?)_\d+(_\d+)?$", LLVM.name(f))
    return m !== nothing && m[1] in LATE_INLINED
end

const GPUTarget = Union{
    GPUCompiler.GCNCompilerTarget, GPUCompiler.PTXCompilerTarget,
    GPUCompiler.SPIRVCompilerTarget, GPUCompiler.MetalCompilerTarget,
}

function GPUCompiler.optimize!(
        job::GPUCompiler.CompilerJob{<:GPUTarget}, mod::LLVM.Module, relocs::GPUCompiler.Relocations;
        opt_level = 2
    )
    for f in LLVM.functions(mod)
        late_inlined(f) || continue
        attrs = LLVM.function_attributes(f)
        delete!(attrs, :noinline)
        push!(attrs, LLVM.EnumAttribute(:alwaysinline))
        # Julia declares that a function's loads of its arguments read memory that never changes.
        # That holds only for a call: inlined into a loop that refills the arguments, LLVM could
        # load them before they are written.
        foreach(GPUCompiler.strip_julia_const_region_metadata_from_derived_uses!, LLVM.parameters(f))
    end
    # Then GPUCompiler's own `optimize!`.
    return invoke(
        GPUCompiler.optimize!, Tuple{GPUCompiler.CompilerJob, LLVM.Module, GPUCompiler.Relocations},
        job, mod, relocs; opt_level
    )
end
