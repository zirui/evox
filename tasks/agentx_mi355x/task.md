# DeepSeek-V4.1-Flash AgentX C64 on MI355X

Optimize only the checked-in InferenceX vLLM recipe for the TP4/C64 point on four AMD MI355X GPUs.

## Formal contract

- Base: InferenceX `b8283ffe94bb71b03fc4928e6cae08199d224a75`.
- Recipe: `dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml`.
- Model: `deepseek-ai/DeepSeek-V4.1-Flash`.
- Trace: `semianalysis_cc_traces_weka_062126`.
- AgentX harness: `1.0.6`, seed 42, concurrency 64.
- Hardware: four AMD MI355X GPUs.
- Short screen: the official 1,200-second `agentx-fast` shape.
- Full confirmation: the canonical 3,600-second replay.
- Score: full-replay output token throughput; higher is better.
- A candidate becomes eligible only after both phases are submission-valid, complete, and below AgentX's 10% request-error ceiling.

The short phase only rejects broken candidates. It never supplies the formal score. The full phase uses a fresh server deployment and is the only source of accepted performance.

## Trusted runner

Set `EVOX_AGENTX_RUNNER` to an absolute executable outside the candidate worktree. Evox calls it once per phase:

```text
RUNNER --candidate TREE --phase short|full --duration 1200|3600 \
  --recipe RELATIVE_RECIPE --concurrency 64 --output DIRECTORY
```

The runner owns allocation, container/server startup, cleanup, and the official AgentX invocation. A successful phase must write:

- `runtime.json` with the exact source digest and runtime provenance;
- exactly one `profile_export_aiperf.json` below the output directory;
- raw launcher, server, and benchmark logs.

`runtime.json` must contain:

```json
{
  "hardware": "MI355X",
  "gpu_count": 4,
  "model": "deepseek-ai/DeepSeek-V4.1-Flash",
  "model_revision": "40-64 lowercase hex revision",
  "dataset": "semianalysis_cc_traces_weka_062126",
  "trace_revision": "40-64 lowercase hex revision",
  "agentx_version": "1.0.6",
  "recipe": "inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml",
  "concurrency": 64,
  "duration_s": 1200,
  "random_seed": 42,
  "source_sha256": "candidate source digest",
  "image_digest": "sha256:...",
  "runner_sha256": "trusted runner file digest"
}
```

For non-baseline trials, image, model, and trace provenance must match trial `0000`. A runner may report unavailable allocation/model/image infrastructure by writing `failure.json` with `status=resource_wait` before exiting nonzero. Candidate crashes, OOMs, hangs, malformed exports, and failed replay checks are invalid candidates, not free retries.

Only the formal judge output is evidence. Do not modify benchmark, trace, model, judge, or harness files.
