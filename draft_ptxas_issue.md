# ptxas miscompiles `zext(mul.hi.u32) - param` at -O1 and above: high word off by -2^32 when the low 32 bits of the parameter are zero

## Summary

`ptxas` generates wrong code for the 64-bit subtraction of a kernel parameter from a
zero-extended `mul.hi.u32` result. When the low 32 bits of the parameter are zero, the high
32 bits of the difference are too small by one: the result is off by exactly -2^32. It looks
like the carry of the negated low word is lost.

- Wrong at `-O1` and `-O3` (the default). Correct at `-O0`.
- Wrong only for `sub.s64`. The same code with `add.s64` is correct.
- Wrong only when the low 32 bits of the run-time operand are zero (`0`, `2^32`, `-2^32`).
  Correct for `1` and `2^32 + 5`.

The symptom in a real program was `CUDA_ERROR_ILLEGAL_ADDRESS`: the value is an array
offset, so the store went 2^32 elements before the array.

## Reproducer

`repro.ptx`:

```
.version 7.0
.target sm_75
.address_size 64

.visible .entry repro(
	.param .u64 out,
	.param .u64 y
)
{
	.reg .b32 	%r<4>;
	.reg .b64 	%rd<8>;

	ld.param.u64 	%rd1, [out];
	ld.param.u64 	%rd2, [y];
	mov.u32 	%r1, %tid.x;
	or.b32 	%r2, %r1, 32;
	mul.hi.u32 	%r3, %r2, 477218589;
	cvt.u64.u32 	%rd3, %r3;
	sub.s64 	%rd4, %rd3, %rd2;
	cvt.u64.u32 	%rd5, %r1;
	shl.b64 	%rd6, %rd5, 3;
	add.s64 	%rd7, %rd1, %rd6;
	st.global.u64 	[%rd7], %rd4;
	ret;
}
```

Assemble with `ptxas --gpu-name sm_89 -O1 --output-file repro.cubin repro.ptx`, load the
module, and launch `repro` with one block of 32 threads, `out` pointing to 32 `int64`
elements and `y` as below.

Thread `t` (0 to 31) should store `((t | 32) * 477218589 >> 32) - y` to `out[t]`, which is
`(t | 32) / 9 - y`. For `t = 0` that is `3 - y`.

## Expected and actual results

`out[0]`, for `sub.s64`:

| `y` | expected | `-O0` | `-O1` / `-O3` |
|---|---|---|---|
| 0 | 3 | 3 | **-4294967293** |
| 1 | 2 | 2 | 2 |
| 4294967296 (2^32) | -4294967293 | -4294967293 | **-8589934589** |
| -4294967296 | 4294967299 | 4294967299 | **3** |
| 4294967301 (2^32 + 5) | -4294967298 | -4294967298 | -4294967298 |

Every wrong value is off by -4294967296. With `add.s64` in place of `sub.s64`, all five
values are correct at every optimization level.

## Environment

- `ptxas` built on Sun_Oct_12_19:25:36_Pacific_Standard_Time_2026 (the one shipped with
  CUDA.jl's toolkit artifact); the output above is from this build.
- Earlier, the same failure was seen with every `ptxas` build that was tried, eight builds
  dated from 2024-03 to 2026-10.
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU (sm_89), driver 616.56, Windows 11.

## How it arises in practice

LLVM's NVPTX back-end emits this pattern for an unsigned division by a constant that is not
a power of two (here `x ÷ 9`, as a multiply-high), followed by the subtraction of a 64-bit
run-time value. It was found in a Julia GPU kernel compiled through CUDA.jl with Julia 1.12;
Julia 1.10 (LLVM 15) emits different code for the same source and does not hit it.

## Workaround

Add the negated value instead of subtracting (negate on the host and pass that), or
assemble with `-O0`.

## Driver script (Julia, CUDA.jl)

The table above was produced by assembling the PTX with each optimization level and
launching it through CUDA.jl:

```julia
using CUDA

# `ptx(op)` returns the PTX above with `op` ("sub" or "add") as the 64-bit operation
expected(op, y) = [(op == "sub" ? (-) : (+))(Int64(((t | 32) * 477218589) >> 32), y) for t in 0:31]

arch = "sm_$(capability(device()).major)$(capability(device()).minor)"
ptxas = first(CUDA.CUDACore.CUDA_Compiler.ptxas().exec)
dir = mktempdir()
for op in ("sub", "add"), opt in ("-O0", "-O1", "-O3")
    source, cubin = joinpath(dir, "$op.ptx"), joinpath(dir, "$op$opt.cubin")
    write(source, ptx(op))
    run(`$ptxas --gpu-name $arch $opt --output-file $cubin $source`)
    f = CuFunction(CuModule(read(cubin)), "repro")
    for y in (0, 1, 2^32, -2^32, 5 + 2^32)
        out = CUDA.zeros(Int64, 32)
        cudacall(f, Tuple{CuPtr{Int64}, Int64}, out, y; threads = 32)
        println(op, " ", opt, ", y = ", y, ": ", Array(out) == expected(op, y) ? "correct" : "WRONG")
    end
end
```
