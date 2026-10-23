# MXFP4 full backend-bundle race

Optimize the production gfx950 path from seeded BF16 operands through dual
quantization, layout, dispatch, and dense NT GEMM. The immutable baseline is
`84e0457157bd077561cb34e3cb526aeaa28635f2`. Only the six production files in
`task.toml` are candidate-writable; the existing `mxfp4_gemm` task is
independent.

## Bundle contract

The task-owned judge, not candidate benchmark code, runs these complete bundles:

- `flydsl`: FlyDSL dual quantization and FlyDSL GEMM (the unchanged default);
- `hip_flydsl`: the direct C++/HIP canonical dual quantizer and FlyDSL GEMM;
- `flydsl_hipblaslt`: canonical FlyDSL dual quantization and hipBLASLt GEMM;
- `hip_hipblaslt`: the direct C++/HIP canonical dual quantizer and hipBLASLt GEMM;
- `aiter`: the direct C++ dual quantizer emitting AITER's shuffled A/B scales
  and shuffled B data, followed by tuned AITER GEMM with `preshuffled=True`;
- `flydsl_aiter`: canonical FlyDSL dual quantization for both operands, trusted
  C++ `shuffle_scale` on both scales and `shuffle_weight` on B, then tuned direct
  AITER `gemm_a4w4(..., bpreshuffle=True)`.

Every bundle starts from the same seeded BF16 tensors. Timing includes both dual
quantizations, required layout work, dispatch, and GEMM. All use production UOS
scale-rounding mode 2 and the role recipes: weights use 2-D scaling in both
orientations; inputs and gradients use canonical row scaling and RHT for the
transposed result.

A candidate may define `MXFP4_BUNDLE_TABLE` in
`primus_turbo/pytorch/kernels/gemm/gemm_fp4_impl.py`. Its type must be exactly
`dict`; keys must be exact, correctly typed `(M, N, K, left_role, right_role)`
workload tuples and values must be exactly `flydsl`, `hip_flydsl`,
`flydsl_hipblaslt`, `hip_hipblaslt`, `aiter`, or `flydsl_aiter`.
It must also define the small pure public helper
`select_mxfp4_bundle(M, N, K, left_role, right_role)`, returning the table value
or `flydsl` for every absent key, including the judge sentinel. Unsupported keys,
names, helper disagreement, and fallbacks are invalid. With no table, every shape
selects `flydsl`, preserving unchanged-baseline eligibility. In timing and
correctness modes the task judge always races both hipBLASLt bundles as well as
`flydsl`, `hip_flydsl`, and both AITER bundles wherever an audited kernel is available,
regardless of whether a table exists. The selected bundle alone determines the
formal score; the bundle oracle remains a reported
metric, and candidate timing code is never run.

Whenever a table exists, a production-path forward/backward smoke instruments the
public helper and GEMM calls independently of the optional packed-layout API. It
requires exactly the role-aware forward `(input,weight)`, dgrad
`(gradient,weight)`, and wgrad `(gradient,input)` keys and the corresponding
FlyDSL/AITER/hipBLASLt backend and preshuffle decisions. Both hipBLASLt bundles
propagate `BackendType.HIPBLASLT` with `preshuffled=False`; `aiter` maps to
`BackendType.AITER` with `preshuffled=True`, while `flydsl_aiter` maps to AITER
with `preshuffled=False` so canonical FlyDSL quantization is retained and the
backend performs the trusted shuffles. The role/table-driven quantization source
remains unchanged. No role arguments
are added to the low-level custom op.

The existing optional direct packed-scale FlyDSL experiment remains supported
but is not required. Its explicit layout propagation, pack/unpack round trips,
and dispatcher cache separation retain their existing checks.

## Correctness and profile

Correctness covers all 15 unique FLUX MBS32 dimensions and forward,
input/activation, weight, and gradient roles. It checks canonical quantized bytes,
4096 deterministic output samples, an independent sampled dot-product reference,
full-output finiteness and aggregates/projections, unseen inputs, and immutable
inputs. `flydsl`, `hip_flydsl`, both hipBLASLt bundles, and both AITER bundles on
all four audited shapes are always run from identical inputs; each bundle's output is checked
against both the canonical FlyDSL result and the independent reference, and
task-owned call records prove the selected backend ran.

A task-owned `rocprofv3` trace and PMC run on scored shape
`(16384,3072,21504)` must contain matching trace/counter records for the selected
bundle's MXFP4 dual quantizer and GEMM, with samples for every requested counter.
Matching is affirmative: `flydsl` requires a FlyDSL dual kernel plus
`kernel_gemm_4w`; `hip_flydsl` requires `quantize_mxfp4_dual_kernel` plus
`kernel_gemm_4w`; each hipBLASLt bundle requires its named FlyDSL or HIP dual
quantizer plus a hipBLASLt/Cijk kernel; `aiter` requires the HIP dual plus
`gemm_a4w4`/the audited AITER kernel-54 symbol; and `flydsl_aiter` requires the
FlyDSL dual kernel, both trusted shuffle operations, and the same AITER GEMM.
Cross-backend fallback is rejected, and exact kernel names are recorded.

The judge binds the C++ dual-quant, hipBLASLt, `shuffle_scale`, and
`shuffle_weight` operations, installed AITER `can_handle`, and
`get_aiter().gemm_a4w4` before candidate modules execute.
hipBLASLt is called directly with production NT, MX_BLOCKWISE, BF16, beta=0,
and no output tensor. AITER is then called
directly, never through a candidate backend implementation. Its tuned P0 registry
is fixed from the audited
`examples/mlperf/flux1/mxfp4_pareto_b_aiter_gemm.csv`: kernel ID 54 covers
`(16384,3072,21504)`, `(21504,3072,16384)`, `(3072,15360,16384)`, and
`(16384,3072,15360)`. Both AITER bundles race only on those four shapes. The
missing timed `(16384,15360,3072)` cells are explicitly reported unavailable. AITER
installation, `can_handle`, tuning, or runtime failures are `resource_wait`.

## Timing and score

The scored Pareto-B P0 shapes, each weight 38, remain exactly:

- `(21504,3072,16384)` gradient/input;
- `(16384,3072,21504)` gradient/weight;
- `(16384,15360,3072)` gradient/weight;
- `(3072,15360,16384)` gradient/input;
- `(16384,3072,15360)` input/weight.

The other ten dimensions, including single-up forward (MXFP8 in Pareto-B), are
correctness-only. Score scope is unchanged: total weight 190 and no OmniFlow run.

Three fresh-process `baseline,candidate,candidate,baseline` blocks use original,
reversed, and rotated deterministic shape orders. Every timed bundle cell has 10
warmups and 31 event samples and records raw samples, median, p10, p90, and MAD.
Bundle order rotates across samples. The candidate latency used for scoring is
the table-selected bundle; the score remains the median block log-speedup
(equivalently each block's geometric paired ABBA speedup), higher is better. The
result also reports a per-shape bundle latency table and the weighted
bundle-oracle speedup, without changing the score.

Eligibility requires every timed cell MAD/median at most 10%, trial block scores
spanning at most 3%, and baseline-vs-baseline ratios in a range containing 1.0
with at most 4% spread. All stability values remain reported, and timing
instability is `resource_wait`. Missing gfx950,
ROCm dependencies, immutable checkout, profiler, or required AITER resources is
`resource_wait`; baseline semantic/checksum failures are `error`; candidate
correctness, table, dispatch, timeout, payload, or profile-contract failures are
`invalid`.

## Promotion gate

OmniFlow qualification remains a separate later worktree run. Do not launch it
from this judge. Promotion requires this judge to report `status=ok` and
`score >= 1.15`, then pin the candidate commit and retain the later workload's
correctness, convergence, memory, and profile artifacts.
