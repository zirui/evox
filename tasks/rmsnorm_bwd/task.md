# RMSNorm backward on MI355X

Optimize `candidate.py` and `kernel.flydsl` for the `rmsnorm_bwd` workload from kernel-evals. The seed is the five-kernel FlyDSL implementation adopted from auto-kernel's `rmsnorm_bwd_9f71a26e21-333c34` campaign. Structural changes belong in `candidate.py`; `kernel.flydsl` is the small compile-time knob surface consumed by that implementation.

## Formal contract

- Correctness and timing come from kernel-evals across all configured cases.
- GPU performance is compared with `primus.rmsnorm`; CPU is correctness-only.
- Timed GPU inputs are fresh and timed outputs are validated.
- Every eligible trial requires parsed `rocprofv3` trace and PMC evidence.
- The score is kernel-evals objective-device geometric-mean speedup and is always higher-is-better.
- Missing GPU, runtime dependencies, profiler, or benchmark roots are `resource_wait`, not negative optimization evidence.

## Profile-driven loop

After every formal trial, read its `result.json` and the referenced profile artifacts. Use top-kernel duration, occupancy pressure, VGPR/SGPR/LDS use, MFMA fraction, memory-instruction fraction, and L2 hit rate to choose the next hypothesis. Prefer one attributable structural or launch-configuration change per trial; do not stack unrelated changes.

Default roots can be overridden with `KERNEL_EVALS_ROOT`, `AUTO_KERNEL_ROOT`, and `ROCPROF_SKILL_ROOT`.
