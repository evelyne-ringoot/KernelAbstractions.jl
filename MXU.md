# MXU development notes

This guide summarizes the matrix-multiply unit (MXU) work and links to the full briefs,
research, reviews, and drafts collected from the repository root.

Prioritize no impact on existing performance and compilation, low impact on precompile
time, abstraction, and a low amount of code. Add a few low-level hooks that fit into the
same high-level interface. The pre-change KernelAbstractions library is the standard
for high-quality, low-volume, performant, abstract code.

The implementation provides five block operations (`mxu_load_a`, `mxu_load_b`,
`mxu_fill`, `mxu_muladd`, `mxu_store!`), a software fallback, and NVIDIA and AMD
instruction adapters. `mxu_config` selects the instruction and block shape.
`mxu_blocks` distributes output blocks, and `mxu_muladd!` computes a whole product
for one output block and adds it to C. The kernel rules and source describe the
implemented interface. [Kernel guide](docs/src/kernels.md) ·
[Configuration and operations](src/mxu.jl) ·
[Block helpers](src/mxu_blocks.jl)

Recorded execution covers an NVIDIA RTX 4060 Laptop GPU and the PoCL CPU backend.
AMD instruction emission was checked offline. Native Hopper and Blackwell instructions,
Metal matrices, and OpenCL cooperative matrices remain development proposals in these
documents. Test and benchmark reports belong with the revision and device that produced
them. [PR draft](draft_pr.md#testing)

| Need | Document |
| --- | --- |
| Understand the change, coverage, tests, benchmarks, and limitations | [PR draft](draft_pr.md) |
| Run the tests, examples, instruction checks, and benchmark on another device | [Hardware brief](brief_hardware_agents.md) |
| Follow how a CPU kernel reaches OpenCL and PoCL | [OpenCL introduction](opencl.md#codex-opencl-brief) |
| Investigate native matrices through SPIR-V, OpenCL, and PoCL | [OpenCL research and missing compiler/runtime support](opencl.md#opencl-issue) |
| Investigate Apple SIMD-group matrix operations and edge handling | [Metal integration proposal](metal_integration.md) |
| Diagnose the recorded NVIDIA assembler failure | [ptxas bug report and reproducer](draft_ptxas_issue.md) |

The overlapping Hopper and Blackwell briefs explore different API and storage choices.
Their version numbers label alternatives. The proposals describe further work, and their
recommendations differ.

| Brief | Proposal or question |
| --- | --- |
| [Blackwell v1](nvidia_design.md#brief-blackwell-v1) | Establish the hardware constraints and propose how native instructions could fit. |
| [Blackwell v2](nvidia_design.md#brief-blackwell-v2) | Rejected because of complexity. Uses 128-work-item MXUs, shared operand buffers, explicit completion, and alternating stages. |
| [Blackwell v3](nvidia_design.md#brief-blackwell-v3) | Keep the five block operations and stage and wait inside multiplication, with tensor-memory lifetime managed around the kernel. |
| [Blackwell v5](nvidia_design.md#brief-blackwell-v5) and [NVIDIA research](nvidia_design.md#proposal-nvidia-mxu-abstraction) | Put native staging, multiplication, waiting, and resource lifetime inside the whole-product `mxu_muladd!` call. |
| [Scoped Blackwell accumulator](api_design.md#codex-blackwell-brief) | Let a workgroup own an accumulator for a scope and update it in place across the K loop. |
| [Explicit resource operations](api_design.md#codex-brief) | Expose acquire, prepare, multiply, wait, and store so the kernel controls operand reuse and multiple live accumulators, with a review appended. |
| [Cooperative helpers](api_design.md#coop-brief) | Share staging and edge-handling helpers across backends that load matrix blocks collectively. |

The common experiment is to measure the existing `mma.sync` path on the target GPU,
prove one native block multiplication correct, then compare native execution and
resource costs. The detailed hardware checklist is in the hardware brief. The API
choices above depend on ownership of live accumulators, barrier participation, and
safe reuse of operand storage. [Hardware brief](brief_hardware_agents.md)

The owner confirmed that all review items are resolved. For the reasoning behind earlier
choices, read the full handover. Descriptions and source line numbers in dated documents
refer to their recorded snapshots. [Review status](decisions.md#review-status) ·
[Implementation handover and decisions](decisions.md#full-agent-debrief-claude)
