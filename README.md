# Evox

Evox runs coding agents against a measurable goal. Workers propose changes in isolated Git worktrees. A **task judge** checks correctness and scores each candidate. Workers use the results to decide what to try next.

The core manages worktrees, trial budgets and shared memory. Each task chooses its runtime, hardware, checks and metrics. The [toy task](tasks/toy/task.md) runs on CPU. Some ML recipes use [ROCm](docs/rocm.md); CUDA recipes are planned, not bundled.

## Quick start

Use Python 3.11+, Git and a clean checkout on a Unix-like system. Live runs also need the `pi` CLI with a configured model. `--dry-run` previews the command without launching agents or evaluating code.

```bash
git clone https://github.com/zirui/evox.git
cd evox
python3 -m pip install -e .
evox "Maximize the toy value" --task toy --dry-run

# Start two workers with one shared trial budget.
evox run "Maximize the toy value" --task toy --swarm 2 --run-dir ../toy-climb
```

Use a new run directory outside the source repository. From another shell, after the baseline finishes:

```bash
evox status ../toy-climb
evox board --run ../toy-climb
```

## Multi-agent design

One Pi primary coordinates a [single writer](docs/agent-loop.svg) by default. With `--swarm N`, it starts N persistent, in-process worker sessions. Each writer has a private worktree. All share one baseline, message board, judge slot and trial budget.

![Evox hillclimb: parallel workers share findings and bid for evaluation. A score chart and a parent tree show how trial 4 sets a record by building on trial 2, even though trial 2 was below the best score.](docs/swarm-hillclimb.svg)

### Shared hillclimb (`--swarm N`)

1. **Explore.** Workers choose hypotheses independently, share findings and submit bids. Only writers that have finished editing compete. Others keep working while the judge runs.
2. **Evaluate.** The highest ready bid wins the next evaluation, not a hardware allocation. The judge records the outcome. Only an eligible, strictly higher score replaces the best.
3. **Branch.** The evaluated writer resumes from the best patch or can choose an earlier trial. In the example, #2 loses to #1 but later becomes the parent of #4. Both #2 and #4 earn a record bonus; #3 does not.

Each writer starts with 3 credits and earns 1 per charged trial. [Example auction](docs/agent-loop-swarm.svg): a bid of 3 beats 1 and costs 2. Ties favor the earlier bid. The winner pays 1 if alone, otherwise the runner-up bid plus 1, capped at its own bid. A record pays 1 extra per non-baseline submission on its parent chain. The loop stops on budget exhaustion, no remaining work or `resource_wait`.

### Shared memory and corrections

**Posts are interpretations, not scores.** Workers receive recent findings on their first turn and changes since their last turn thereafter. Corrections reach workers before their next turn, without interrupting edits.

```bash
# Example: post 1 is a hypothesis; trials 0, 1 and 2 have finished.
run=../toy-climb
evox board --run "$run" --post 'The change improves the score'
evox board --run "$run" --post 'First comparison' --supports 1 --evidence 0 1
evox board --run "$run" --post 'Repeat disagrees' --refutes 1 --evidence 2
evox board --run "$run" --disputed
evox board --run "$run" --retract 3  # withdraw your own post
```

Identical statements within a scope share evidence. Repeated citations of one trial count once. Counter-evidence marks a claim disputed; retractions preserve the original record. Use `--all` for the archive or `--since POST_ID --after-trial TRIAL_ID` for updates.

From a worker checkout, add `--reply ID` to a post to join a thread or `--bid N` to submit a candidate. `--sync [TRIAL]` **discards the draft and withdraws its bid**. Omit the trial for the current best or use `0` for the baseline. Do not manually run `eval --next` during a live swarm.

### Independent runs

Use `--peer DIR` to read [another campaign](docs/swarm.svg) without sharing its budget or adopting its winner. With `--swarm`, peers contribute findings only. The Git base, trusted task hashes and optional judge-provided `memory_scope` must match. A scope change marks old findings stale; without a scope label Evox cannot detect external environment changes.

Use `evox compare RUN_A RUN_B` to inspect completed runs. Verify environmental comparability yourself. See [design notes and experiments](docs/swarm2.md).

## Task contract

A task consists of `task.toml`, `task.md` and a judge. Pass `--task NAME` or `--task PATH`; otherwise Evox checks `./task.toml` and then looks for a unique recipe name in the problem text.

```toml
schema_version = 1
name = "toy"
goal = "Maximize VALUE without making it negative or greater than 10."
repo = "../.."  # relative to tasks/toy/task.toml
base = "HEAD"
budget = 3
timeout = 30
writable = ["tasks/toy/project/value.py"]
judge = ["python3", "{task_dir}/judge.py"]
```

`writable` accepts repository-relative globs. Optional `primary_command` overrides the Pi command; use `{prompt}` for the generated assignment.

Evox appends `--candidate <worktree> --output <json-path>` to the judge command. The judge owns validation, measurement and optional profiling. A minimal successful result:

```json
{"status":"ok", "eligible":true, "score":5, "profile":{"status":"skipped"}}
```

Scores must be finite and higher is better. Failed checks cannot be eligible. `invalid` and `error` consume a trial, including judge timeouts. `resource_wait` preserves the candidate and bid without charging. `profile.status` can be `ok`, `skipped`, `resource_wait` or `error`.

See the [toy judge](tasks/toy/judge.py), [preprocessing checks](tasks/sft_mask/task.md), [distributed training checks](tasks/fsdp2_update/task.md) and [ROCm runtime guide](docs/rocm.md). Keep runtime setup and external verifiers in the task, not the scheduler.

## Run artifacts and safety

- `worktree/` holds the verified best after the run. `history.jsonl` links hypotheses, parents and results. `trials/NNNN/` holds the patch relative to the pinned base, judge output and logs. Trial `0000` is the baseline.
- `state.json` holds campaign state and swarm posts. `usage.jsonl` records model usage, and `summary.md` reports results and estimated cost where pricing is available.

Evox checks changes against `writable` and hashes trusted task files. **A worktree is not a sandbox.** Agents and judges run with the caller's permissions. Isolate untrusted code and enforce resource limits outside Evox.
