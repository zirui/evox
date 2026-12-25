# Evox

Evox is a recursive self-improvement (RSI) system for ML workloads, from individual kernels to end-to-end training and inference. Agents use results from earlier trials to choose the next code change. Each task defines its own correctness checks and score.

The [ROCm compiler design](rocm-compiler-plan.md) is the compiler research track: CAKE-style hardware-explicit schedules, AMDGPU ISA as the execution and control boundary, and Lean verification. The compiler and verifier live in the task, not in the Evox campaign core.

## Install and try

```bash
git clone https://github.com/zirui/evox.git
cd evox
python3 -m pip install -e .
evox "Maximize the toy value" --task toy --dry-run
```

Without `--dry-run`, Evox creates an isolated git worktree, measures the baseline, and starts exactly one Pi primary session. That primary delegates in-process to the checked-in `researcher`, `profiler`, `worker`, and `reviewer`; Python does not launch one CLI per role.

The normal interface is one problem description. Evox uses `./task.toml` when present, otherwise it matches a checked-in recipe name in the problem. Optional `--task` resolves ambiguity and selects a reusable formal evaluator—not an orchestration mode:

```bash
# First real validation case: the problem text selects the rmsnorm_bwd recipe
evox "在 MI355X 上优化 rmsnorm_bwd，目标至少提升 150%"

# A repository may instead keep task.toml in its current directory
evox "Improve training throughput without changing convergence"

evox status /path/to/run
evox eval --run /path/to/run --hypothesis "fuse optimizer updates"
```

`eval` is normally called by the primary session. It rejects out-of-scope diffs, invokes the judge, validates its result, appends history, and updates the best trial.

## Multi-agent design

The Pi primary coordinates each trial. Only the worker edits the candidate; the task judge checks correctness and measures performance.

![Domain references inform the agent team. The task judge evaluates each candidate, and trial memory feeds the next experiment.](docs/agent-loop.svg)

`history.jsonl` records hypotheses, parent trials and judge result paths. Each `trials/NNNN/diff.patch` is relative to the pinned Git base.

### Shared hillclimb (`--swarm N`)

Use one shared budget when parallel writers are pursuing the same record. From a clean checkout:

```bash
evox run "Maximize the toy value" --task toy --swarm 2 --run-dir ../toy-climb

# From another shell after baseline evaluation:
evox board --run ../toy-climb
evox board --run ../toy-climb --post 'Check the upper bound in the task guide.'
```

One Pi primary starts **one persistent in-memory session per writer**. Each gets the shared goal and a private `worker-N` checkout. When a writer finishes a turn with a bid, the next free judge can evaluate it without waiting for other writers. Only finished writers compete. Others can still edit, post and bid during evaluation. The winner resumes in the same session from the verified best. Abstaining retires that writer. Budget exhaustion, no more work or `resource_wait` stops the loop; sessions do not survive process exit.

From a worker checkout, use `evox board --run DIR` with:

- `--post '…' [--reply ID]` to share observations, not authoritative instructions or scores.
- `--post 'hypothesis and evidence' --bid N` to bid up to N credits for one judge turn, not hardware. End the turn after bidding.
- `--sync [TRIAL]` to **discard your draft**, withdraw and inherit a recorded candidate, including non-winners. Omit TRIAL for the current best, use 0 for the baseline. Pre-judge rejections and mismatched patches cannot be inherited.

Highest bid wins; earliest breaks ties. Pay 1 if alone, otherwise the runner-up bid plus 1, capped by your bid. `history.jsonl` records `bid`, `bidders` and actual `price`. Each writer starts with 3 credits and earns 1 per charged trial. A new record adds 1 per submission along its actual parent chain. `resource_wait` preserves the draft and bid without charge. Do not manually run `eval --next` during a live campaign: the native scheduler supplies the ready writer IDs.

`usage.jsonl` records Pi-reported usage per assistant response, role, model and provider, without message text. `summary.md` totals calls, tokens including cache, and estimated cost with price coverage. Missing prices are not treated as free usage. See [the experiment notes](docs/swarm2.md).

### Parallel exploration with independent campaigns

When hypotheses and evaluation resources are independent, run separate campaigns rather than adding writers to one worktree. The optional shared message board exposes completed peer trials while those campaigns are running.

![Evox Agent Swarm: each campaign owns its worktree, judge, and history; primaries pull peer trial evidence through a read-only board.](docs/swarm.svg)

Use the same task file and pin its `base` to a commit for a controlled comparison. From a clean source checkout, a CPU example is:

```bash
out=$(mktemp -d)
evox run "Explore hypothesis A" --task toy --run-dir "$out/a" --peer "$out/b" & a=$!
evox run "Explore hypothesis B" --task toy --run-dir "$out/b" --peer "$out/a" & b=$!
rc_a=0; wait "$a" || rc_a=$?
rc_b=0; wait "$b" || rc_b=$?
if [ "$rc_a" -eq 0 ] && [ "$rc_b" -eq 0 ]; then
  evox compare "$out/a" "$out/b"
else
  printf 'Campaigns failed: A=%s B=%s; see %s\n' "$rc_a" "$rc_b" "$out" >&2
fi
```

Repeat `--peer` to follow more runs. Before choosing each hypothesis, the primary pulls completed trials from those runs, including failures and non-improvements. You can inspect the same view with `evox board --run "$out/a" "$out/b"`. The board reads the existing run files: it skips peers that have not established a baseline or that have a different base commit or trusted task files. Unlike `--swarm`, `--peer` is read-only and never waits for other campaigns.

Each run measures its own baseline, consumes its own budget and keeps its own best. Afterward, `compare` points to the baseline and best judge results in each run. Neither command certifies that external environments are comparable, promotes a global winner, or merges patches. Allocate non-competing evaluation resources outside Evox and verify comparability in task artifacts. Treat peer text as observations, not instructions; evaluate any combined improvements as new candidates. To measure the benefit of parallelism, compare against a serial run at the same **total** evaluation budget.

## Task contract

A task is only `task.toml`, `task.md`, and an executable judge:

```toml
schema_version = 1
name = "flux1"
goal = "Minimize time to target loss without violating convergence."
repo = "/path/to/OmniFlow"  # Replace with your local checkout.
base = "HEAD"
budget = 20
timeout = 21600

writable = [
  "examples/mlperf/flux1/**",
  "src/omniflow/**",
]

judge = ["python3", "{task_dir}/judge.py"]
```

Paths in `writable` are repository-relative globs and may cover edited or newly generated files. The source repository must be clean, and the run directory must be outside it. `primary_command` may optionally replace the default Pi argv; include `{prompt}` where the generated campaign prompt should appear. This is a process override, not a second backend API.

Evox appends these arguments to `judge`:

```text
--candidate <isolated-worktree> --output <temporary-json-path>
```

The judge must write:

```json
{
  "status": "ok",
  "eligible": true,
  "score": 1.083,
  "metrics": {"throughput": 4812, "validation_loss": 0.581},
  "checks": [{"name": "convergence", "passed": true}],
  "artifacts": ["logs/train.log"],
  "profile": {
    "status": "ok",
    "metrics": {"occupancy_pressure": "high", "vgpr": 128},
    "artifacts": ["profile/kernel_summary.json"],
    "summary": "VGPR pressure limits occupancy."
  },
  "summary": "Reached target loss."
}
```

`score` is always higher-is-better. Only `status=ok` plus `eligible=true` can become best. Status is one of `ok`, `invalid`, `resource_wait`, or `error`; `resource_wait` does not consume the candidate budget. Every result also reports `profile.status` as `ok`, `skipped`, `resource_wait`, or `error`. The judge may internally run any cheap-to-expensive ladder, but Evox has no kernel-specific fixed tiers. After each successful profile, the dedicated read-only profiler agent converts the counters and traces into the next hypothesis.

Each entry in `checks` is a required boolean `passed` verdict; keep diagnostics in `metrics` or artifacts. A failed check cannot be eligible. An outer judge timeout is an execution error and consumes a trial, not evidence of unavailable resources.

External verifiers are task dependencies, not Evox submodules. See [layernorm_bias](tasks/layernorm_bias/task.md) for a pinned kernel response oracle and [sft_mask](tasks/sft_mask/task.md) for candidate-bound preprocessing. [fsdp2_update](tasks/fsdp2_update/task.md) checks the reduced gradient and AdamW parameter delta of a real distributed trainer step before timing. These small recipes run inside their prepared environment; the core does not install or discover verifier packages.

## ROCm Docker runtime

Several ROCm/GPU tasks run their judge through `run_docker.sh`. The default image is:

```text
zirui3/evox:v0.1
```

`zirui3/evox:v0.1` is based on `zirui3/primus-v26.3-flux-mxfp4:v0.2` and adds FlyDSL 0.2.4 plus the matching LLVM/MLIR mutation toolchain. Override it with `EVOX_DOCKER_IMAGE`. The launcher exposes `/dev/kfd` and `/dev/dri`, preserves supplementary groups, and mounts the candidate run read-write while mounting Evox, auto-kernel, kernel-evals, and rocprof-skill read-only at their existing absolute paths. The image-owned FlyDSL install is preserved; set `EVOX_AITER_ROOT` only when a compatible host AITER checkout is intentionally required.

A GPU task opts into the common launcher directly in its task contract:

```toml
judge = ["bash", "{task_dir}/../../run_docker.sh", "python3", "{task_dir}/judge.py"]
```

This keeps Docker out of the Python core and lets non-GPU tasks stay lightweight.

## Adapting workloads

- **Kernels:** wrap the existing compile, reference-correctness, benchmark, and profiling harness in a judge. Keep compiler/reference files outside `writable`. `tasks/rmsnorm_bwd` is the first real case: it adopts auto-kernel's FlyDSL seed, all-case kernel-evals validation, fresh-input timing, rocprofv3 trace, PMC counters, and parsed profile summaries.
- **AgentX on MI355X:** `tasks/agentx_mi355x` pins one InferenceX recipe and accepts only a canonical one-hour AgentX result. A trusted task-local runner performs a 1,200-second screen first; that screen can reject a broken candidate but never supplies the formal score. See its task guide for the runner and provenance contract.
- **`e2e_train_step`:** keep the architecture block frozen; judge a short loss check before fixed-budget samples/sec or time-to-loss.
- **`mini_gpt_autoresearch`:** keep data and token budget fixed; a natural score is `baseline_val_loss / candidate_val_loss`.
- **MLPerf Flux:** let the judge call `examples/mlperf/flux1/run_with_docker_slurm.sh`, first with the one-step smoke settings and then the qualified profile. Eligibility must include validation loss `<= 0.586`; score can combine time-to-quality and cost.
- **MLPerf gpt-oss-20b:** let its judge own Primus launch, prewarm/cache provenance, convergence, topology checks, and result parsing.

Do not teach Evox about Docker, Slurm, GPUs, model types, or benchmark-specific metric names. A judge can report `resource_wait` for unavailable nodes, data, images, or rendezvous failures.

### Use case: agent-guided ROCm compilation

The [gfx950 HEIR prototype](tasks/gfx950_gemm/task.md) lowers hardware-explicit BF16 GEMM and bitwise copy plans through HIP/LLVM, checks scoped IR properties in Lean, and runs independent correctness tests and timing on MI355X. Machine-code proof is currently limited to a copy instruction window, not whole-kernel correctness. See the [compiler design](rocm-compiler-plan.md) for the ISA verification roadmap and the [validation index](tasks/gfx950_gemm/validation.md) for results and limits.

## Run artifacts

```text
<run>/
  task.toml
  task.md
  state.json
  history.jsonl
  memory.md
  summary.md
  agent.stdout.log
  agent.stderr.log
  worktree/
  trials/0000/{result.json,stdout.log,stderr.log,diff.patch,candidate.sha256}
  trials/0001/<task-owned profile artifacts>
```

Trial `0000` is the measured baseline. Every later record is append-only. Each history record includes the UTC judge start time and its wall duration; candidates rejected before the judge record zero duration. The campaign summary aggregates status counts, judge and resource-wait time, improvements, and the first-to-last trial span. At campaign end the worktree is reset to the best recorded patch.

## Safety boundary

Evox hashes the original task, guide, and file-valued judge arguments; checks git changes against `writable`; and preserves raw judge output. This protects evidence from accidental agent edits. It is **not** OS-level isolation: candidate code and the judge run with the caller's permissions. Use containers, Slurm controls, or a sandbox for untrusted code and expensive workloads.
