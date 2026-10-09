# Flux MXFP4 kernels

Optimize the two shared FlyDSL kernels used by Pareto-B and zero-BF16. This campaign writes only Primus-Turbo and targets **100 samples/GPU/s on one 8-GPU MI355X node**. OmniFlow integration is handled by the separate `flux1` task.

## Fixed environment

- Primus-Turbo source: clean worktree `/shared_nfs/zirui/code/Primus-Turbo-evox-flux1`.
- Primus-Turbo base: `e2d9f1d7285f3e77e9f02bdc2ad802f9322ab5f0`.
- Candidate isolation: the Evox worktree; the judge extracts the immutable base commit separately.
- OmniFlow: the runner exports commit `d94824d37f30bfd9fb7df8ba795511f7a1cf856e` from clean worktree `/shared_nfs/zirui/code/OmniFlow-evox-flux1`; the source checkout is never mounted directly.
- Docker: the default base is `zirui3/primus-v26.3-flux-mxfp4:v0.3`, required to resolve to `sha256:6088c41bc3bf68ef4d43d49a783944e6950a172ece18953d067580f587aa9f9f`; environment overrides must provide both values.
- Cache: the default is `/shared_nfs/zirui/runs/mxfp4-pr-adoption-crs/raw-v03c-pareto-b/cache-1n-exact.tar.zst`.
- Topology: `1*8*32*4=1024`.

Evox records the candidate digest. The runner records the pinned commits, resolved Docker image IDs, node, config, and cache for every training phase. It exports OmniFlow into a phase-local directory and never edits either source tree.

## Ladder and score

1. Compare immutable-base and candidate kernels on the six production FLUX linear classes, including forward, dgrad, and wgrad correctness.
2. Run matched one-node Pareto-B reference and candidate jobs.
3. Check loss parity and compute the exact steps 40–240 wall rate from timestamps.
4. Optionally profile the candidate when `FLUX1_MXFP4_ENABLE_PROFILE=1`.

The one-node score is `one_node_wall_rate / 100`. Logged throughput medians are diagnostic only. Run a separate `FLUX1_RECIPE=zero_bf16` OmniFlow campaign to verify shared-kernel gains on zero-BF16. Four-node TTQ is deferred until the winning Primus commit and derived image are pinned and moved to DCCS; it is intentionally absent from this fast kernel campaign.

Use one attributable change per trial. Prioritize measured MXFP4 GEMM, dual quantization, scale packing, and layout costs. Do not add benchmark-only dispatch, generated probes, or A6W4 paths.
