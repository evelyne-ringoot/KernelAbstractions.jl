# Stampede3: running on the `pvc` and `h100` nodes

Sources: TACC user guide (docs.tacc.utexas.edu/hpc/stampede3, updated 2026-11-16), `qlimits` /
`sinfo` / `scontrol` on the cluster (2026-12-12), and a colleague's Julia setup steps.
The `pvc` setup was run as a job and passed (2026-12-13). The `h100` queue was never reached:
H100 runs moved to another cluster (2026-12-14), so the `h100` parts below are untested here.

## The nodes

| | `pvc` | `h100` |
|---|---|---|
| GPUs per node | 4 × Intel Data Center GPU Max 1550 (124 GB each) | 4 × NVIDIA H100 (guide lists "96GB") |
| CPU / RAM | 2 × 48-core Xeon 8480, 1 TB | 2 × 48-core Xeon 8468, 1 TB |
| Nodes | 18 in the partition (guide says 20) | 24 |
| Charge | 3 SU per node-hour | 4 SU per node-hour |
| Julia backend | oneAPI.jl | CUDA.jl |

Limits, same for both queues: 4 nodes per job, 48 h, 2 running jobs, 4 submitted.
Minimum charge is 15 minutes.

## Rules that differ from other clusters

- A job always gets whole nodes: all 4 GPUs and 96 cores, and you pay for all of them.
- `--gres`, `--gpus-per-task` and `--mem` are rejected. Pick the queue with `-p`, nothing else.
- Don't request or exclude specific nodes. Don't run work on login nodes.
- `sbatch` only works on login nodes ("sbatch not available on compute nodes"), and a compute
  node cannot ssh to a login node without MFA. Submit from a login-node terminal.
- `-A <allocation>` is needed when the account has more than one allocation (this one has two).

## Submitting

Interactive (what to use for setup and debugging):

```bash
srun --pty -N 1 -n 1 -t 0:30:00 -p pvc /bin/bash -l      # or -p h100
idev -p pvc -N 1 -n 1 -m 30                              # TACC's wrapper, same thing
```

Batch (`sbatch job.sh`):

```bash
#!/bin/bash
#SBATCH -J ka-run
#SBATCH -o ka-run.o%j
#SBATCH -e ka-run.e%j
#SBATCH -p pvc                 # or h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:30:00
#SBATCH -A <allocation>

export LD_LIBRARY_PATH=""      # required for Julia, see below
cd $SCRATCH/<rundir>
julia --project=. script.jl
```

Monitor: `squeue -u $USER`, `showq -u`, `scancel <jobid>`, `qlimits`, `sinfo -p pvc,h100`.

## File systems

| | Quota | Notes |
|---|---|---|
| `$HOME` | 15 GB, 300k files | backed up; `~/.julia` is a symlink to `$WORK/.julia` (since 2026-12-15) |
| `$WORK` | 1 TB, 3M files | not backed up |
| `$SCRATCH` | none | run jobs here; files untouched for 10 days are purged |
| `/tmp` | 3.5 TB | node-local on GPU nodes |

## Julia

1. Log in: `ssh -l <user> stampede3.tacc.utexas.edu -o MACs=hmac-sha2-512` (MFA required).
2. Install once: `curl -fsSL https://install.julialang.org | sh`, and check `~/.juliaup/bin` is on `PATH`.
3. **In every shell and job script: `export LD_LIBRARY_PATH=""`.** TACC's modules put Intel and
   Python libraries first, and Julia then loads the wrong ones (seen here: Pkg fails with a
   zstd version mismatch until it is cleared). It resets each time you enter a node.
4. Keep GPU packages out of this repo's `Project.toml`: use a separate project directory that
   `Pkg.develop`s the repo and adds `oneAPI` or `CUDA`.
5. **Keep the depot off `$HOME`.** `~/.julia` (8.9 GB, including the juliaup-installed Julia)
   was moved to `$WORK/.julia` on 2026-12-15 and `~/.julia` is now a symlink to it, so every
   `~/.julia/...` path below still works. Don't replace the symlink with a real directory.
   `source $WORK/ka-gpu/env.sh` does steps 2 and 3 and also puts a second depot,
   `$WORK/julia-depot`, first (`JULIA_DEPOT_PATH`), so new downloads and caches land there while
   everything already in `~/.julia` is reused. With it sourced, "the global environment"
   below is `$WORK/julia-depot/environments/v1.13/`, not `~/.julia/environments/`.

### Intel GPUs (`pvc`), once, on a pvc node

```bash
julia --project=. -e 'using Pkg; Pkg.add("oneAPI")'
julia --project=. ~/.julia/packages/oneAPI/<slug>/res/local.jl
julia --project=. -e 'using oneAPI; display(oneAPI.oneL0.devices())'
```

`local.jl` finds the node's Intel GPU driver libraries and records them as preferences, so
oneAPI.jl uses the system driver instead of its bundled one. Afterwards
`~/.julia/environments/v<julia version>/LocalPreferences.toml` must contain `NEO_jll`,
`libigc_jll` and `oneAPI_Level_Zero_Loader_jll`, and `devices()` should list the GPUs:
8 entries per node, although the node has 4 cards.

### NVIDIA GPUs (`h100`)

CUDA.jl downloads its own CUDA toolkit; the cluster has no `cuda` module. The catch on a
shared depot (CUDA.jl docs, "Shared depots"): the toolkit is chosen when CUDA.jl is
**precompiled**, from the driver visible at that moment. Precompile it on a node without an
NVIDIA driver (login, skx, pvc) and it is cached as non-functional for every node.

- Precompile CUDA only on an h100 node, and set `JULIA_PKG_PRECOMPILE_AUTO=0` elsewhere so
  `Pkg.add` / `Pkg.instantiate` don't do it behind your back.
- Once the driver version is known, pin it with `CUDA.set_runtime_version!(v"<toolkit>")`
  so every node selects the same toolkit.

## Ready-made environment: `$WORK/ka-gpu`

One project with CUDA.jl 6.6.0, oneAPI.jl 2.11.0 and this repo's KernelAbstractions
(`Pkg.develop`), plus the jobs that finish the setup and verify it.

| File | What it does |
|---|---|
| `pvc.sbatch` | instantiate, run oneAPI's `local.jl`, precompile, run `verify.jl oneAPI` |
| `h100.sbatch` | instantiate, select the CUDA toolkit on the node, precompile, run `verify.jl CUDA` |
| `verify.jl` | lists devices; `A = randn(10,10)` on the device, `B = A*A`, compared with the CPU; one KernelAbstractions kernel |
| `env.sh` | `PATH`, empty `LD_LIBRARY_PATH`, depot on `$WORK`, no automatic precompilation |
| `submit.sh` | submits both; run it on a login node |

```bash
bash $WORK/ka-gpu/submit.sh          # on a login node
tail $WORK/ka-gpu/logs/*.out         # ends with "RESULT ...: PASS" and "== done: exit 0"
```

Status:

- **`pvc`: verified 2026-12-13** (job 3825397, node c551-010, 1 min 37 s in total).
  `local.jl` found the system driver in `/lib64`; all three checks pass, Float32 and Float64,
  with this repo's KernelAbstractions 0.10.9.
- **`h100`: not used.** The jobs waited over a day behind about 80 others and were cancelled
  on 2026-12-14. H100 runs happen on another cluster, following `brief_h100.md` in the repo.

Queue behaviour seen 2026-12-13: `pvc` and `skx-dev` jobs start within minutes; `h100` is full
of 48 h jobs and a new job waits two to four days. One `pvc` device is one stack of a card
(half of it), which is why a node lists 8.
