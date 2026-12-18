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

# Branch history

`er/tensorcores_intel` was rebased onto `main` at `1a27f98` on 2026-12-18. In a clone from before
that, run `git fetch` and `git reset --hard origin/er/tensorcores_intel`. To keep unpushed commits,
run `git rebase --onto origin/er/tensorcores_intel 8de06e7` instead. Do not merge the two histories.
