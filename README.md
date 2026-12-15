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

```bash
evox "Maximize the toy value" --task toy -n 3
```

Inspired by [mini-swarm](https://github.com/Awayfaring/mini-swarm), `-n` starts **read-only research peers**, not parallel writers. The primary seeds a `swarm` phase with distinct questions citing formal artifacts. Peers share a `research_queue`: `list`, `add`, `claim`, `complete`, and `release`. They discover follow-up questions, claim one unit at a time, and read each other's reports. Claims are atomic within the one Pi process; exiting peers release unfinished claims. No peer may edit the candidate, and the primary cannot start the writer or formal evaluation until all peers have stopped.

Each phase uses a fresh queue bound to the current best trial. Its queue, ordered mutation log, unit reports, and final peer reports are saved under `<run>/research/<phase>/`. These are research artifacts, **not correctness or score verdicts**; `complete` means investigated. The primary reads the reports, picks one evidence-backed hypothesis for the single worker, and invokes the same task judge and shared trial budget. Old questions must be checked against current evidence before they are seeded again.

A phase defaults to 300 seconds and 20 turns per peer; the `swarm` tool can set `timeout` (1–3600 seconds) and `maxTurns` (1–100). There are at most 32 units per phase. Timeout, failure, and cancellation preserve completed reports and release unfinished claims; peers with no worthwhile work exit instead of polling. Cancellation is cooperative, not a process-kill guarantee: slow setup or providers can delay settlement. Phase status distinguishes complete, incomplete, error, timeout, and cancelled. Files are an audit trail, not automatic crash recovery: a killed Pi process can leave claims recorded, and the next invocation starts a new phase. Peers run directly through the in-process SDK; their audit trail is the queue/events/report files, not Pi nested-tool records, and Evox does not aggregate peer model usage. This is a research swarm, not a shared-checkout writer swarm or a cross-process queue service. Omitting `-n` (or using `-n 1`) keeps the original single-researcher workflow.

![Domain references inform the agent team. The task judge evaluates each candidate, and trial memory feeds the next experiment.](docs/agent-loop.svg)

`memory.md` records each hypothesis and links to its result. `history.jsonl` links each evaluated candidate's Git commit to its parent: the best trial when the candidate was submitted.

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
  research/0001/{queue.json,events.jsonl,unit-1.md,researcher-1.md}
  worktree/
  trials/0000/{result.json,stdout.log,stderr.log,diff.patch,candidate.sha256}
  trials/0001/<task-owned profile artifacts>
```

Trial `0000` is the measured baseline. Every later record is append-only. Each history record includes the UTC judge start time and its wall duration; candidates rejected before the judge record zero duration. The campaign summary aggregates status counts, judge and resource-wait time, improvements, and the first-to-last trial span. At campaign end the worktree is reset to the best recorded patch.

## Safety boundary

Evox hashes the original task, guide, and file-valued judge arguments; checks git changes against `writable`; and preserves raw judge output. This protects evidence from accidental agent edits. It is **not** OS-level isolation: candidate code and the judge run with the caller's permissions. Use containers, Slurm controls, or a sandbox for untrusted code and expensive workloads.
