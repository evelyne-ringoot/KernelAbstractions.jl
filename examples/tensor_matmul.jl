# INCLUDE ROCM
using KernelAbstractions, Test
using KernelAbstractions: mxu_muladd!
include(joinpath(dirname(pathof(KernelAbstractions)), "../examples/utils.jl"))

# Each 16×16 workgroup updates one 64×64 tile of C.
@kernel function tiled_muladd!(C, @Const(A), @Const(B), ::Val{Factor} = Val(())) where {Factor}
    work = @mxumem (eltype(A), eltype(C)) (64, 64, 64) factor = Factor
    @uniform begin
        r, c = @index(Group, NTuple)
        rows = (64 * (r - 1) + 1):min(64 * r, size(C, 1))
        cols = (64 * (c - 1) + 1):min(64 * c, size(C, 2))
        ct = view(C, rows, cols)
        for first_k in 1:64:size(A, 2)
            ks = first_k:min(first_k + 63, size(A, 2))
            mxu_muladd!(work, ct, view(A, rows, ks), view(B, ks, cols))
        end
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
