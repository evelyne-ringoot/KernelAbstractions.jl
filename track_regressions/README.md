# Tracking performance regressions on `er/tensorcores`

Find every commit of the branch that made `optimized_matmul!` slower on your GPU and the exact
cause of each loss. For each cause, say whether undoing it on the newest commit would make the
kernel faster today and why, or which later commit already removed it. Write one report per GPU
model you have. Set up as in the [hardware brief](../brief_hardware_agents.md), time as in the
[PR draft's method](../draft_pr.md#method) and use the [MXU terms](../MXU.md#terms).

## Definitions

- **Shape:** a pair of `workgroupsize` and `tile`.
- **Best time** of a commit at a size: its fastest launch among the candidates of step 3. Compare
  best with best. The two launches may have different parameters.
- **Loss** from a commit A to a later commit B: `1 − (best time of A) / (best time of B)`.
- **Regression:** a loss of more than 10% at 4096² from one timed commit to the next. A loss of
  10% or less is noise.
- **512²** has lower priority. Start it when 4096² is finished through step 6, and mark only a loss
  of more than 25%: read 25% wherever steps 4 to 6 say 10%.

## Steps

1. **List the commits** after `git fetch`. The first command gives every commit, each a row of
   the report. The second gives the commits that change your device's code. Time only those: every
   other commit runs the same code as the timed commit before it and takes its time.

   ```bash
   git log --first-parent --reverse --format='%h %ad %s' --date=short c2da2bc..origin/er/tensorcores
   git log --first-parent --reverse --format='%h' c2da2bc..origin/er/tensorcores -- src lib Project.toml \
       examples/tensor_matmul_optimized.jl ext/AMDGPUExt.jl   # your backend's file: or CUDACoreExt.jl, oneAPIExt.jl
   ```

   `c2da2bc` (draft proposal for mxu integration) is the last commit without the example.
2. **Choose the shapes** once per size, from every sweep you have on this GPU. Which `factor` and
   `step` win changes with the code; the good shapes stay mostly the same.
   - **Keep a shape** if its fastest launch is within 25% of the fastest launch of the same sweep.
     Compare only launches of one commit with each other.
   - **Sweeps of several commits:** apply this to each sweep and keep the shapes of all of them. One
     sweep is enough to keep a shape.
   - **Launch table:** also keep the shape of every row the draft's launch table has held for this
     GPU, also of a row for `every GPU`. This prints all rows by commit:
     `git log --first-parent --reverse -p --format='commit %h' c2da2bc..origin/er/tensorcores -- draft_pr.md | grep -E '^commit|^\+\| .*² \|'`
   - **Oldest commit:** the sweeps are of recent code. On the first commit of the second list, time
     every shape of the [confirmation brief](../brief_api_confirm.md#run) with every `factor` at one
     `step`, or without `step` as in step 3, and treat the result as one more sweep.
   - **Gaps:** a sweep must have every shape with every `factor` at one `step` at least. Time what is
     missing on the sweep's commit first. Without a sweep, time this much on the newest commit.
   - **Max 1550:** keep shapes within 50%, because a launch's time depends on the launches before it
     in the same process.
3. **Time the commits of the second list** as scheduled jobs, each commit in its own
   `git worktree` and Julia environment outside the repository. On every commit and size:
   1. Every `factor` that the tile accepts, for each kept shape, at the `step` of that shape's
      fastest launch in the sweeps.
   2. For the ten fastest of these, every launch with one parameter changed: every other `step`,
      `p` and `q` of `factor` each halved and doubled, and the `tile` and the `workgroupsize` before
      and after in the confirmation brief's lists. Time each launch once.
   3. The five fastest of all again. Their fastest is the commit's best time.

   The first two are the **candidates**, about 60 to 140 launches per size on the AMD GPUs. Time them
   as in the sweep, several in one process: fastest of seven launches after two warmups. On the
   Max 1550, and for the five fastest on every GPU, each launch runs in its own process: fastest of
   17 launches after five warmups. Check every result exactly against the CPU.

   Pass `workgroupsize`, `tile` and `factor` on every commit. Pass `step` from `3572f57` (MXU work
   areas loaded by the user) on; earlier commits have no such keyword, so leave `step` out there.

   Keep the GPU model, Julia version, backend package revision and timing script the same for every
   commit, so that only KA changes, and keep the script outside the worktrees. A candidate that fails
   to compile, compiles for over 15 minutes or gives a wrong result has no time on that commit:
   write which. If a commit does not load with your backend package revision, use the one that
   commit's `draft_pr.md` names under Dependencies and write it in the row.
4. **Check a loss above the threshold before calling it a regression.** A is the previous timed
   commit and B the slower one.
   - **Other parameters.** If the shape of B's best launch is not a kept shape, B's fastest launch may
     lie further out. Time that shape on A and B as in step 3, and keep it for the later commits.
   - **Noise.** Time A's best and B's best again in one job, in the order A, B, B, A.

   It is a regression if the loss is still above the threshold.

   Also compare the newest commit with the fastest commit of the series. If that loss is above the
   threshold and no regression in the list accounts for it, report the pair as one more regression.
5. **Find the exact cause** of each regression: the smallest change in `git diff A B` that,
   undone alone, removes the loss.
   - List the separate changes in `git diff A B` over the paths of step 1.
   - Generate the code of A's best launch on A and on B, as in the hardware brief, and compare:
     the MXU instruction and its count, the loads and bounds checks inside the K loop, registers and
     spills, and calls that were not inlined (`call` in PTX, `s_swappc` in AMD ISA,
     `OpFunctionCall` in SPIR-V).
   - Test each suspected change: in a copy of B's worktree undo only that change, or apply only it
     to A, and time it. It is the cause when this alone brings the loss to 10% or less. If two
     changes each account for part of the loss, report both with their times. Reading the diff is
     not a verification. Without a confirming test, write `not verified` and what you tried.
   - Record three things: the file and function with what the change did, its effect on the
     generated code with the counts on A and on B, and the test with its time.
6. **Test the cause on the newest commit:** would undoing it today make the kernel faster? The
   time alone does not tell: a later change can make up for a cause that is still in the code.
   - If the change of step 5 is no longer in the newest commit's code, find the commit that
     removed it, `git log --first-parent --oneline B..origin/er/tensorcores -- <file>`, and confirm
     it with the generated code before and after that commit.
   - If all or part of the change is still there, undo that and nothing else in a copy of the
     newest commit's worktree. Time the candidates on the copy as in step 3. Then time the five
     fastest launches of the newest commit and of the copy on both, in one job, in the order newest,
     copy, copy, newest, and compare best with best. Generate the code of
     the newest commit's best launch on both and compare as in step 5.

   | Column | Value | Meaning |
   | --- | --- | --- |
   | Undone on the newest commit | `already removed by <commit>` | The change is not in the newest commit's code. Its effect is in the generated code before that commit and not after it. Say what the commit changed. |
   | Undone on the newest commit | `undo gains <loss>` | The newest commit loses more than 10% against the copy. Say which effect the undo removes from the generated code, with the counts on both. |
   | Undone on the newest commit | `undo gains nothing` | The newest commit loses 10% or less against the copy. Say why, from the two generated codes: a later commit removed the effect in another way (name the commit and what it changed), or the effect is still there and costs no time (say what shows that). |
   | Undone on the newest commit | `cannot be undone` | Later code depends on the change, or the copy gives a wrong result. Say what depends on the change. |
   | Time | `recovered at <commit>` | From that commit on, the loss against A is 10% or less. |
   | Time | `not recovered` | The newest commit loses more than 10% against A. |

   If the cause is `already removed` or `undo gains nothing` and the time is `not recovered`, find
   the second cause as in step 5.

## Report

Write `track_regressions/<GPU>.md` and fill it as results arrive, so that another agent can
continue from it. Start with the GPU, node, Julia version, backend package revision, timing script
and the kept shapes, each with the sweep's commit or the launch-table row it comes from. Then one
table per size with every commit of the first list, and one table of regressions. The rows below
show the format; their values are invented.

```markdown
## 4096²
| Commit | Date | Subject | Best (µs) | `workgroupsize` | `tile` | `factor` | `step` | Loss | Mark |
| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: | --- |
| `aaaaaaa` | 2026-12-20 | MXU: … | 561.9 | `(8, 8)` | `(128, 128)` | `(8, 1)` | 16 | −2% | |
| `bbbbbbb` | 2026-12-20 | PR draft: … | same code as `aaaaaaa` | | | | | | |
| `ccccccc` | 2026-12-22 | MXU: … | 655.0 | `(16, 16)` | `(128, 256)` | `(4, 8)` | 16 | 14% | **regression 1** |

## Regressions
| # | Size | A → B | Loss | Exact cause | Effect on the generated code | Verified by | Undone on the newest commit | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 4096² | `aaaaaaa` → `ccccccc` | 14%, 561.9 → 655.0 µs | <file and function, what the change did> | <what differs, with the counts on A and on B> | <the test of step 5 and its time> | `undo gains nothing`, 548.0 against 551.2 µs: <why> | `recovered at ddddddd` |
```

## Limits

- Report regressions, do not fix them. Change code only in a worktree copy, for the tests of
  steps 5 and 6.
- Do not commit, push or edit `draft_pr.md`: the draft records only the current revision.
- Keep working until every commit has a row and every regression has its exact cause and both
  values of step 6. A job waiting in the queue is not a reason to stop. If something cannot run,
  name the missing rows and the reason.
