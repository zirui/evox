# FlyDSL MXFP4 GEMM for FLUX MBS32

Optimize the default BF16 dense NT path of `gemm_mxfp4_flydsl_kernel` on
gfx950. Only `primus_turbo/flydsl/gemm/gemm_mxfp4_kernel.py` is writable.
Preserve that entry point and its canonical per-32-K E8M0 scale layout.

## Formal contract

- Correctness is checked on all 15 unique FLUX MBS32 GEMM dimensions, including
  the six P0 dimensions, against both an independent sampled reference and the
  immutable `84e04571` implementation. Inputs use production
  `float4_e2m1fn_x2` data and `float8_e8m0fnu` nonuniform per-block scales.
- Timing uses the task-owned harness, CUDA events, repeated batches, and the
  production FlyDSL entry point. Every timed call sees a newly mutated scale
  pool; all timed outputs are retained through validation, an unseen post-timing
  input is checked, and inputs must remain unchanged. Candidate benchmark code
  is never run.
- The score covers the default BF16 NT raw GEMM only; quantization and natural
  NN/TN layout conversion are outside this task. It is
  `baseline weighted time / candidate weighted time`, hence higher is better.
  Each all-FP4 pass has weight 38. Dimensions shared by two passes—
  `(8192,12288,3072)`, `(8192,3072,12288)`, and `(8192,3072,3072)`—have merged
  weight 76, giving a fixed total call weight of 684.
- Eligibility also requires valid workload payloads and parsed `rocprofv3`
  trace and PMC evidence for `(16384, 21504, 3072)`. The same expected FlyDSL
  MXFP4 GEMM name must occur in trace and counter summaries with samples for all
  requested counters.
- Missing GPU, FlyDSL/ROCm dependencies, immutable checkout, or profiler is
  `resource_wait`. After the baseline succeeds, candidate failures, timeouts,
  invalid profile payloads, and missing target dispatches are `invalid`;
  baseline checksum mismatch is `error`.

Read the per-shape timings and parsed profile artifacts after every trial. Make
one attributable kernel or launch-policy change at a time; do not add benchmark
special cases or bypass the canonical scale path.
