# Running ROCm tasks

These dependencies belong to individual [tasks](../tasks), not the Evox scheduler. Check the task guide for required repositories, devices, data and permissions before launching a run.

## Docker launcher

Some tasks use [run_docker.sh](../run_docker.sh) in their `task.toml`:

```toml
judge = ["bash", "{task_dir}/../../run_docker.sh", "python3", "{task_dir}/judge.py"]
```

The default image, `zirui3/evox:v0.1`, is based on `zirui3/primus-v26.3-flux-mxfp4:v0.2` and includes FlyDSL 0.2.4 and its LLVM/MLIR toolchain. Override it with `EVOX_DOCKER_IMAGE`. Set `HIP_VISIBLE_DEVICES` to an available device (default `0`). The launcher exposes `/dev/kfd` and `/dev/dri`, preserves supplementary groups, and mounts the run read-write. It mounts Evox and available `auto-kernel`, `kernel-evals` and `rocprof-skill` checkouts read-only at their original paths. Set `EVOX_CODE_ROOT` for a different checkout root and `EVOX_AITER_ROOT` only when a compatible host AITER checkout is required.

## Recipes

- [RMSNorm backward](../tasks/rmsnorm_bwd/task.md): optimize a PyTorch seed with fresh-input validation, rocprofv3 traces and performance counters. Start with `evox "Optimize rmsnorm_bwd on MI355X" --dry-run`.
- [AgentX](../tasks/agentx_mi355x/task.md): a short screen can reject a candidate, but only the canonical one-hour run can score it.
- [FLUX](../tasks/flux1/task.md): the task owns training launch, convergence checks and time-to-quality scoring.
- [gfx950 HEIR](../tasks/gfx950_gemm/task.md): hardware-explicit BF16 GEMM and copy plans, HIP/LLVM lowering, scoped Lean checks and independent timing. The machine-code proof covers a copy instruction window, not an entire kernel. See the [compiler roadmap](../rocm-compiler-plan.md) and [validation index](../tasks/gfx950_gemm/validation.md).
