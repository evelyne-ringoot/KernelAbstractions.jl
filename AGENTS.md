# Working on MXUs

When changing or reviewing the matrix multiply-accumulate implementation, follow the
[MXU abstraction guidelines](MXU.md#reviewing-mxu-abstractions).

# Running on hardware

Each device has a handoff brief. Follow the brief for the device you have, schedule builds
and GPU runs on that cluster, and record the results in the [PR draft](draft_pr.md).
[AMD](brief_hardware_agents.md) · [NVIDIA H100](brief_h100.md) · [Stampede3 cluster](stampede3.md)

# Wrapping more instructions in a backend package

To add matrix instructions to CUDA.jl or oneAPI.jl, follow the
[instruction brief](brief_backend_instructions.md).
