# INCLUDE ROCM
using KernelAbstractions, Test
using KernelAbstractions: mxu_muladd!, mxu_width, mxu_count
include(joinpath(dirname(pathof(KernelAbstractions)), "../examples/utils.jl"))

# One workgroup keeps its output in shared memory across two caller-selected K tiles.
@kernel function shared_tile!(C, @Const(A), @Const(B))
    work = @mxumem (eltype(A), eltype(C)) (64, 64, 64)
    shared = @localmem eltype(C) (64, 64)
    @uniform begin
        ct = view(shared, axes(C, 1), axes(C, 2))
        lane, threads = @index(Local, Linear), mxu_width(work) * mxu_count(work)
        for i in lane:threads:length(C)
            ct[i] = C[i]
        end
    end
    @synchronize()
    @uniform for k in 1:64:size(A, 2)
        ks = k:min(k + 63, size(A, 2))
        mxu_muladd!(work, ct, view(A, :, ks), view(B, ks, :))
    end
    @uniform for i in lane:threads:length(C)
        C[i] = ct[i]
    end
end

A = KernelAbstractions.ones(backend, Float16, 37, 70)
B = KernelAbstractions.ones(backend, Float16, 70, 43)
C = KernelAbstractions.ones(backend, Float32, 37, 43)
shared_tile!(backend, (16, 16))(C, A, B; ndrange = (16, 16))
synchronize(backend)
@test all(==(71.0f0), Array(C))
