# Evox

Evox is a recursive self-improvement (RSI) system for ML workloads, from individual kernels to end-to-end training and inference. Agents use results from earlier trials to choose the next code change. Each task defines its own correctness checks and score.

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

Inspired by [mini-swarm](https://github.com/Awayfaring/mini-swarm), `-n` sets the number of **read-only research slots**, not the number of writers. The primary submits a batch of distinct questions; the next free slot takes the next question. Reports return in question order. The primary picks one evidence-backed hypothesis for the worker, then evaluates it against the same shared trial budget. The queue is in memory for that batch only. Omitting `-n` (or using `-n 1`) keeps the original single-researcher workflow.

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

External verifiers are task dependencies, not Evox submodules. See [layernorm_bias](tasks/layernorm_bias/task.md) for a pinned kernel response oracle and [sft_mask](tasks/sft_mask/task.md) for a candidate-bound framework check. These small recipes run inside their prepared environment; the core does not install or discover verifier packages.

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

### Use case: agent-guided ROCm kernel optimization

[Phase 4 of the ROCm optimization discussion](https://chatgpt.com/share/6b000905-9bd4-83ec-8519-2848b7521872) presents this target workflow for generating and optimizing a kernel:

```text
Operator Specification
        |
        v
Generate HIP / Triton / FlyDSL
        |
        v
Compile with ROCm Toolchain
        |
        v
Extract Compiler IR / ISA
        |
        v
Formal Verification
  - Functional correctness
  - Numerical precision
  - Memory safety
  - Concurrency safety
        |
        v
Benchmark on MI355X / MI455X
        |
        v
Performance Analysis
        |
        v
Agent Optimization
        |
        +--------> Repeat
```

In the BF16 GEMM prototype on **MI355X/gfx950**, the candidate is a hardware-explicit IR plan. The judge proves scoped IR properties such as output ownership and memory bounds; a failed or unknown required proof excludes the candidate from ranking. It checks the compiled kernel against PyTorch on device and times it on the GPU. Full coverage of the four proof categories and support for MI455X are design targets.

In a separate **outer loop**, a recurring bottleneck can motivate a compiler change. Evaluate that change with a frozen judge on an independent holdout before adopting it: a speedup on the kernel used for tuning is not evidence of generalization.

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
