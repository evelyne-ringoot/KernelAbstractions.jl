# Working on MXUs

When changing or reviewing the matrix multiply-accumulate implementation, follow the
[MXU abstraction guidelines](MXU.md#reviewing-mxu-abstractions). Use the [MXU terms](MXU.md#terms)
in code, comments, docs, briefs, reports and the PR draft. Existing inconsistencies are listed in
the [terminology brief](brief_terminology.md), to be fixed before merge. Refactors for code quality
and abstractions are listed in the [code quality brief](brief_code_quality.md): its API column says
which of them to list for the user first.

# Working practice

- Write and review Julia code by the [Julia guidelines](julia_guidelines.md).
- Keep a running notes file outside the repository: what you have established, the jobs you
  submitted and why, findings so far and what remains. Another agent must be able to continue
  from it and your logs if you are interrupted.
- Judge performance by a parameter sweep's fastest launch against the other side's fastest.
  Defaults don't matter. A difference of 5–10% or less is noise.

# Running on hardware

Each device has a handoff brief. Follow the brief for the device you have, schedule builds
and GPU runs on that cluster, and record the results in the [PR draft](draft_pr.md).
[AMD and NVIDIA](brief_hardware_agents.md) · [Stampede3 cluster](stampede3.md)

After the Max 1550 changes, the unit grid and the example's new K loop, NVIDIA, AMD and the Max 1550
re-run the suite and their timings with the [confirmation brief](brief_api_confirm.md).

# Wrapping more instructions in a backend package

To add matrix instructions to CUDA.jl or oneAPI.jl, follow the
[instruction brief](brief_backend_instructions.md).

# Branch history

Work on `er/tensorcores`. On 2026-12-19 it was replaced by `er/tensorcores_old` at `d387292` plus
the API change `3572f57`; `er/tensorcores_old` stops at `d387292`. `er/tensorcores_intel_ki05` holds
the KernelInterface 0.5 port. `er/tensorcores` stays on KernelInterface 0.4 and is rebased onto 0.5
once KernelAbstractions.jl#990 merges (decided 2026-12-23); don't port it before.

In an older clone, run `git fetch` and `git switch -C er/tensorcores origin/er/tensorcores`. To keep
unpushed commits from your local `er/tensorcores_intel` (on the fork renamed `er/tensorcores_old`
on 2026-12-23), run `git rebase origin/er/tensorcores` on them. Commits
based on the old `er/tensorcores` (`9b93bba`) need `git rebase --onto origin/er/tensorcores 9b93bba`.
Do not merge the histories.
