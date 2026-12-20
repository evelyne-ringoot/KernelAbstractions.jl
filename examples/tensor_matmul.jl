# INCLUDE ROCM
using KernelAbstractions, Test
using KernelAbstractions: mxu_load!, mxu_muladd!, mxu_store!
include(joinpath(dirname(pathof(KernelAbstractions)), "../examples/utils.jl"))

# Each 16×16 workgroup updates one 64×64 tile of C.
@kernel function tiled_muladd!(C, @Const(A), @Const(B), ::Val{Factor} = Val(())) where {Factor}
    a, b, c = @mxumem (eltype(A), eltype(C)) (64, 64, 8) factor = Factor
    @uniform begin
        gr, gc = @index(Group, NTuple)
        rows = (64 * (gr - 1) + 1):min(64 * gr, size(C, 1))
        cols = (64 * (gc - 1) + 1):min(64 * gc, size(C, 2))
        ct = view(C, rows, cols)
        mxu_load!(c, ct)
        for first_k in 1:8:size(A, 2)
            ks = first_k:min(first_k + 7, size(A, 2))
            mxu_load!(a, view(A, rows, ks))
            mxu_load!(b, view(B, ks, cols))
            mxu_muladd!(c, a, b)
        end
        mxu_store!(ct, c)
    end
end

A = KernelAbstractions.ones(backend, Float16, 67, 70)
B = KernelAbstractions.ones(backend, Float16, 70, 65)
C = KernelAbstractions.ones(backend, Float32, 67, 65)
groupsize = (16, 16)
ndrange = groupsize .* cld.(size(C), 64)
tiled_muladd!(backend, groupsize)(C, A, B; ndrange)
synchronize(backend)
@test all(==(71.0f0), Array(C))
