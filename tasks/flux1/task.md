# Flux one-node E2E

Optimize one fixed GBS1024/MBS32 recipe at a time in OmniFlow. The current campaign target is **100 samples/GPU/s on one 8-GPU MI355X node**. Four-node TTQ is deliberately deferred to a separate DCCS campaign after the one-node winner is pinned.

## Fixed experiment

- Source: clean worktree `/shared_nfs/zirui/code/OmniFlow-evox-flux1`.
- Base commit: `d94824d37f30bfd9fb7df8ba795511f7a1cf856e`.
- Candidate isolation: the Evox worktree; the judge creates a detached reference worktree at the base commit.
- Docker image: set `FLUX1_DOCKER_IMAGE` to an immutable image digest or image ID. The qualified v0.3 ID is `sha256:6088c41bc3bf68ef4d43d49a783944e6950a172ece18953d067580f587aa9f9f`.
- Cache: set `FLUX1_CACHE_SEED` to the exact recipe cache: `raw-v03c-pareto-b/cache-1n-exact.tar.zst` for Pareto-B or `raw-v03-0bf16/cache-1n-exact.tar.zst` for zero-BF16 under `/shared_nfs/zirui/runs/mxfp4-pr-adoption-crs/`.
- Recipe: set `FLUX1_RECIPE=pareto_b` (default) or `zero_bf16`; use separate campaigns for the two recipes.
- Topology: `1*8*32*4=1024` only.

The launcher and task are measurement infrastructure and remain read-only. Candidate writes are limited to the listed Flux configs, model integration, and `fsdp2.py`. Do not mix Primus-Turbo edits into this task; use `flux1-mxfp4` and then pin its image digest here.

## Judge

For each trial the judge runs the detached reference and candidate with the same recipe, image, cache, and topology. It checks short loss parity and computes the exact wall rate over steps 40–240 from log timestamps:

```text
200 steps * 128 samples/GPU / elapsed seconds
```

The formal score is `wall_rate / 100`. Logged throughput-window medians are diagnostic only. The result also reports an idealized 4-node TTQ projection at 93% scaling; it is not qualification evidence.

Set `FLUX1_RUNNER` when launch must occur on a reserved remote node. The runner receives `FLUX1_TREE`, `FLUX1_PHASE`, `FLUX1_RECIPE`, `FLUX_CONFIG`, `OUTPUT_ROOT`, and the fixed launch environment. It must write:

- `launch_manifest.json`: exactly `nodes`, `gpus_per_node`, `local_batch_size`, `gradient_accumulation_steps`, `global_batch_size`;
- `runtime.json`: exactly `docker_image`, `docker_image_id`, `node`, `config`, `cache_seed`.

The runner must preserve the protected launcher's `[flux1]` and `[flux1-runtime]` lines in a `*.log`; the judge compares those actual values with both JSON files and across reference/candidate phases. The judge writes `source.json` itself with the base commit, candidate HEAD, and a digest covering the tracked diff and untracked candidate files. Profiling is off by default; set `FLUX1_ENABLE_PROFILE=1` for one separate rank-0 trace.

## Iteration discipline

Use one hypothesis per trial. Prefer measured shared bottlenecks: MXFP4 quant/pack/layout, direct packed-scale consumption, low-precision parameter AllGather, FSDP block grouping, and communication overlap. Keep Pareto-B math or zero-BF16 math fixed within a campaign. A later DCCS task must verify `4*8*32*1=1024`, convergence, and TTQ `<=2700 s`.
