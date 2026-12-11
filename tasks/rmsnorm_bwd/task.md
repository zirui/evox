# RMSNorm backward on MI355X

Optimize `candidate.py` for the `rmsnorm_bwd` workload from kernel-evals. The task contract, correctness path, benchmark-integrity policy, and profiling workflow are adopted from auto-kernel's RMSNorm campaign. The initial candidate is a small correct PyTorch reference so the agent can generate and evolve a FlyDSL/MLIR or other ROCm implementation from measured evidence.

## Formal contract

- Correctness and timing come from kernel-evals across all configured cases.
- GPU performance is compared with the portable PyTorch baseline; CPU is correctness-only.
- Timed GPU inputs are fresh and timed outputs are validated.
- Every eligible trial requires parsed `rocprofv3` trace and PMC evidence on `rocm_smoke`.
- The score is kernel-evals objective-device geometric-mean speedup and is always higher-is-better.
- Confirmed missing resources are `resource_wait`. A validation or profiling timeout is an execution `error` and consumes a trial; it is not a numerical failure.

## Profile-driven loop

After every formal trial, read its `result.json` and the referenced profile artifacts. Use top-kernel duration, occupancy pressure, VGPR/SGPR/LDS use, MFMA fraction, memory-instruction fraction, and L2 hit rate to choose the next hypothesis. Prefer one attributable structural or launch-configuration change per trial; do not stack unrelated changes.

Default roots can be overridden with `KERNEL_EVALS_ROOT`, `AUTO_KERNEL_ROOT`, and `ROCPROF_SKILL_ROOT`.
