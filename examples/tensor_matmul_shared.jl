# INCLUDE ROCM
using KernelAbstractions, Test
using KernelAbstractions: mxu_load!, mxu_muladd!, mxu_store!, mxu_width, mxu_count
include(joinpath(dirname(pathof(KernelAbstractions)), "../examples/utils.jl"))

# One workgroup puts C in from shared memory, adds A * B eight columns of A at a time and writes it back.
@kernel function shared_tile!(C, @Const(A), @Const(B))
    a, b, c = @mxumem (eltype(A), eltype(C)) (64, 64, 8)
    shared = @localmem eltype(C) (64, 64)
    @uniform begin
        ct = view(shared, axes(C, 1), axes(C, 2))
        lane, threads = @index(Local, Linear), mxu_width(c) * mxu_count(c)
        for i in lane:threads:length(C)
            ct[i] = C[i]
        end
    end
    @synchronize()
    @uniform begin
        mxu_load!(c, ct)
        for k in 1:8:size(A, 2)
            ks = k:min(k + 7, size(A, 2))
            mxu_load!(a, view(A, :, ks))
            mxu_load!(b, view(B, ks, :))
            mxu_muladd!(c, a, b)
        end
        mxu_store!(ct, c)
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
