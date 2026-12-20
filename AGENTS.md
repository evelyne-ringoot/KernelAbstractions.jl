# Working on MXUs

When changing or reviewing the matrix multiply-accumulate implementation, follow the
[MXU abstraction guidelines](MXU.md#reviewing-mxu-abstractions).

# Running on hardware

Each device has a handoff brief. Follow the brief for the device you have, schedule builds
and GPU runs on that cluster, and record the results in the [PR draft](draft_pr.md).
[AMD](brief_hardware_agents.md) · [NVIDIA H100](brief_h100.md) · [Stampede3 cluster](stampede3.md)

After the API change, AMD, Intel and H100 confirm their timings with the
[confirmation brief](brief_api_confirm.md).

# Wrapping more instructions in a backend package

To add matrix instructions to CUDA.jl or oneAPI.jl, follow the
[instruction brief](brief_backend_instructions.md).

# Branch history

Work on `er/tensorcores`. On 2026-12-19 it was replaced by `er/tensorcores_intel` at `d387292` plus
the API change `3572f57`; `er/tensorcores_intel` stops at `d387292`. `er/tensorcores_intel_ki05` holds
the KernelInterface 0.5 port.

In an older clone, run `git fetch` and `git switch -C er/tensorcores origin/er/tensorcores`. To keep
unpushed commits from `er/tensorcores_intel`, run `git rebase origin/er/tensorcores` on them. Commits
based on the old `er/tensorcores` (`9b93bba`) need `git rebase --onto origin/er/tensorcores 9b93bba`.
Do not merge the histories.
