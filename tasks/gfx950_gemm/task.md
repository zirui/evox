# gfx950 HEIR: logical BF16 tasks and aligned execution plans

## Frozen logical contract versus physical kernel

The operator selects `HEIR_CONTRACT` before evaluation. The submitted plan must match it; candidates cannot choose an easier workload. Schema3 separates the logical problem from its aligned kernel allocation. Scores are per logical contract; never compare or aggregate different contracts without a separately frozen protocol.

| Contract | Logical `(M,N,K)` | Kernel `(PM,PN,PK)` |
|---|---|---|
| `bf16_nt_128_512_512_v0` | `(128,512,512)` | same |
| `bf16_nt_8192_576_7168_v1` | `(8192,576,7168)` | same |
| `bf16_nt_4096_6144_4096_holdout_v1` | `(4096,6144,4096)` | same |
| `bf16_nt_127_511_511_padded_v1` | `(127,511,511)` | `(128,512,512)` |
| `bf16_nt_127_129_127_padded_v1` | `(127,129,127)` | `(128,512,512)` |
| `bf16_nt_8191_575_7167_padded_v1` | `(8191,575,7167)` | `(8192,576,7168)` |
| `bf16_nt_4095_6143_4095_padded_v1` | `(4095,6143,4095)` | `(4096,6144,4096)` |

Only these frozen bindings are admitted. Native kernels still require complete tiles; logical tails use an explicit task-side zero-pad/copy/kernel/crop-copy pipeline. They are not native masked-tail kernels.

Source provenance: Primus `primus/configs/models/megatron/deepseek_v3.yaml` and `primus/backends/megatron/core/transformer/multi_latent_attention.py` give KV-down `7168 → 512+64=576`. `primus/configs/models/megatron/llama3_8B.yaml` gives hidden4096, heads32/query-groups8, hence QKV width `(32+2*8)*128=6144`. Token batches and inputs are synthetic, not captured full-model traffic. The third aligned shape was initially a predeclared transfer check; subsequent numerical/contract changes and repeat evaluations are regression evidence, not a newly blind holdout.

- Target: MI355X/gfx950/wave64 only; no silent architecture fallback.
- Logical A `[M,K]`, stored W `[N,K]`, C `[M,N]`; contiguous strides `(K,1)`, `(K,1)`, `(N,1)`, distinct allocations and 16-byte aligned bases.
- `C=A@W.T`, alpha1/beta0, no bias, activation, residual, atomics or previous C reads; forward-only, no autograd/main_grad claim.
- Inputs: BF16 positive zero or finite normals with `2^-126 <= abs(x) <= 1`; negative zero, subnormals, Inf/NaN and larger magnitudes are rejected. Intermediate denormals/rounding are not fully modeled.
- Numerical oracle remains dtype-preserving PyTorch BF16 `A @ W.T`, TF32 and BF16 reduced-precision reduction disabled, `rtol=atol=1e-2`. Neither FP64 diagnostics nor preallocated `torch.mm` substitutes for this oracle.
- Aligned performance reference remains the real public `primus_turbo.pytorch.ops.gemm`, fixed HIPBLASLT with Turbo autotune disabled. Padded logical contracts explicitly use allocating PyTorch `A @ W.T` as performance reference because the raw-dimension Turbo HIPBLASLt call failed in the recorded trial. This is chosen before the run, not a runtime fallback. PyTorch-out remains a separate diagnostic; Turbo settings do not claim to control PyTorch's internal algorithm selection.

The task, checker, emitter, judge, tests, `Layout.lean`, `Schedule.lean` and `reference_plan.json` are trusted development code, not candidate-writable campaign inputs. Only `bf16_nt_seed.json` is candidate-writable. Freeze a new source identity for each trusted revision; old failures and result identities are never relabelled.

## Kernel plan and lowering

Schema3 retains the shallow JSON plan and closed integer-expression AST; no Python eval, dialect hierarchy or backend registry.

- `column_tiles ∈ {1,2,4}`; kernel grid `(PN/(16*column_tiles), PM/32,1)`, block128, workgroup tile `32×(16*column_tiles)`.
- `loop.iterations=PK/32`, `loop.partitions ∈ {1,2,4}` dividing that count. Equal contiguous K-step parts each start an FP32 accumulator; partial results are added in part order before final BF16 RNE conversion. Grouping is explicit numerical semantics, not assumed FP associativity.
- MFMA is fixed `v_mfma_f32_16x16x32_bf16`, controls0; four packed u32 A/B words and four FP32 accumulator words per fragment. Columns share A but own independent B/accumulators/outputs.
- Canonical lane map: A `[l%16,8*(l//16)+e]`, logical B `[8*(l//16)+e,l%16]`, C `[4*(l//16)+j,l%16]`. This is a source-derived target model, not full hardware arithmetic semantics.
- A LDS extent2048; B extent `1024*column_tiles`, slot-relative byte offsets, disjoint slots and task budget8192 bytes. Column i adds16*i to B/output columns and1024*i to B LDS offsets.

| Primitive | Fixed effects / binding |
|---|---|
| `load_a`, `load_b` | Physical global inputs to packed fragments; A all threads, B wave0 only; inactive B is zero |
| `wait_vmem` | VM counter zero drain, with tied live values |
| `store_a`, `store_b` | Packed fragments into named LDS slots; B wave0 only |
| `wait_lds` | LDS counter zero drain, with tied read values |
| `barrier_publish` | Full-workgroup publication after writes complete |
| `read_a`, `read_b` | 16-byte LDS reads, early-clobber outputs, per-fragment provenance |
| `mfma` | Fixed instruction on A/B and the current part's carried accumulator |
| `barrier_retire` | Full-workgroup retirement after all LDS reads complete, not arithmetic completion |

The checker enumerates threads, all K generations and column fragments. It checks intervals, packing/provenance, initialization, ownership and conservative publication/retirement. HIP/LLVM still owns physical registers, instruction scheduling and hazards. ISA mnemonic smoke checks do not establish full translation, EXEC/hazard or floating-point correctness.

For padded logical contracts, one shared `run_candidate` pipeline is used by numerical tests, graph timing, traces and real modules: zero private aligned A/W buffers, copy logical A/W into their prefixes, invoke the same physical HEIR code object, and crop-copy into logical C. Scratch cannot alias logical buffers. Kernel proofs apply to the **physical** allocation; PyTorch adapter semantics are dynamically tested, not silently included in the Lean proof.

## Why tails have independent logical contracts

The earlier compound tail experiment is retained as a failure. On logical `(8191,575,7167)`, padding to `(8192,576,7168)` with partitions2 produced0.013671875 versus the unchanged logical oracle0.02734375 on `cancel0_e17`. An aligned-kernel numeric qualification therefore cannot simply be reused for a different logical problem.

Schema3 fixes the contract boundary rather than dropping the case: every logical contract gets all15 recipes under its own unchanged `A @ W.T` oracle and may select its own data-independent execution plan. Partitions4 is a repair hypothesis for the padded projection, not a claim about the reference's internal reduction. The old partitions2 padded plan must still reject on the same counterexample. Aligned partitions2 contracts must retain their existing gates. All these obligations must pass before declaring the tail capability complete; no input-pattern detection or tolerance change is allowed. The subsequent P4 trial passed all15 logical numeric cases but failed at the native Turbo HIPBLASLt warmup (`HIPBLAS_STATUS_INTERNAL_ERROR`); that run remains an error/ineligible. The new padded-task measurement baseline is explicitly PyTorch, not an unobserved successful Turbo call.

## Running on authorized idle nodes

Read cluster-runner/CRS guidance and recheck owner, node membership, all-GPU utilization/VRAM, KFD processes and containers. Never cancel/split allocations or clear another workload. All CPU/Lean/compile/GPU tests run in the allocated-node container, never a login node.

```bash
HEIR_LEAN_ROOT=/path/to/verified/lean-4.24.0-linux \
HEIR_PRIMUS_ROOT=/path/to/Primus HEIR_MEGATRON_ROOT=/path/to/pinned/Megatron-LM \
HEIR_NODE=AUTHORIZED_IDLE_NODE HEIR_JOB_ID=RUNNING_JOB HEIR_GPU=0 \
HEIR_CONTRACT=SELECTED_LOGICAL_CONTRACT \
  bash tasks/gfx950_gemm/run.sh --candidate CANDIDATE_ROOT --output UNIQUE_RESULT.json
```

Use fresh result paths outside source/candidate trees. The launcher requires current-user RUNNING/exclusive/eight-GPUs-per-node allocation, exact current-host membership in scheduler-expanded NodeList, and ≥960s remaining for the 900s bound. Two snapshots reject running containers, active/unknown KFD status, missing/duplicate GPU rows, or any nonzero utilization/rounded allocated VRAM. Raw VRAM is recorded separately; rounded zero is not zero bytes. Only its own exact container ID is cleaned up. Membership never grants permission to repurpose an unrelated node: operator authorization and idleness are still required.

Pinned image: `sha256:082afc328d867f79ab5c4a46bc29c909bd891e068a32506a10768e6a6cc7e7c8` from validated `zirui3/primus-v26.7-flux:v0.1`; no mutable-tag or different-image fallback. Lean4.24.0 is a read-only, checksum-verified task-local toolchain; binary hash/version are enforced. Primus/Megatron integration uses read-only roots and Megatron commit `d3528a21301db2d12e92912b3ec025dc8a2ed4d6`; tracked dependency cleanliness and imported integration-file hashes are checked. No global installation or compatibility stubs. Import-time warnings/JIT outputs remain evidence.

## Cross-trial identity in a native Evox campaign

Reuse the existing `EVOX_RUN_ROOT` supplied by Evox and the eligible `trials/0000/result.json`; no separate manifest format or controller is introduced. Only trial0000 may bootstrap while its result is absent. Later trials and best replay must find an eligible baseline, uniquely located baseline records and matching artifact checksums. Missing, corrupt, ineligible or foreign records cause an error, never automatic rebaselining. The launcher mounts the baseline directory read-only for later trials.

Before candidate checks/proofs, compare the logical contract, nine trusted-source hashes, image, node/visible GPU, integration Python path and dependency revision against baseline `environment.json`; rehash the external files recorded in `primus-integration.json`. Before proofs compare the Lean root/binary with `layout-proof.json`; compare recorded device/runtime/precision fields before kernel compilation, and actual imported source identities before module execution. Identity drift produces no eligible score. Plan, emitted code and plan-specific proof objects may change; they are evaluated anew, not identity-pinned to the baseline. Allocation IDs may change subject to fresh authorization; node/GPU changes require a new campaign.

Without `EVOX_RUN_ROOT`, invocation remains a standalone development evaluation and `environment.json` records `campaign_root=null`; it is not cross-trial-qualified. This gate covers the explicitly recorded identities, not all Python imports, Lean standard-library contents, host drivers or malicious modification of the authoritative baseline by its owner. Existing per-run source checks, immutable-image policy and deployment isolation still apply. A native campaign still requires a clean committed snapshot.

## Judge ladder and evidence

1. Validate selected logical/physical binding and plan; run checker and audit-parser positive/negative tests.
2. Compile `Layout.lean` and actual-plan `Bound.lean`, proving canonical map equivalence, physical access bounds, local/global ownership, grid/loop/slot assumptions and partition index coverage. Audit all declarations using only `propext`/`Quot.sound`; reject arithmetic mutants with checked concrete counterexamples.
3. Compile `Schedule.lean` and a closed operation-list binding from the actual body. Prove its predicate and universally instantiate all four conditional completion-order lemmas; retain every execution law. Reject actual-list missing-VM/retire predicates. No canonical-order restriction or lockstep-as-hardware substitution.
4. Check actual MI355X/gfx950; compile/unbundle, inspect/hash/load the exact physical ELF; retain source, options, metadata and both proof-record bindings.
5. Run 33 independent single-MFMA lane/packing litmus cases with exact FP32 comparison.
6. Run **15 logical GEMM recipes ×4 repeats**: random0/1, zero, one, impulses31/32/K−1, and cancellation recipes with A1, balanced W ±1 prefixes/suffixes of K//4+shift and middle2^-exponent; shift0/1, exponent16/17/18/19. Logical inputs are validated before dispatch. Preserve logical input bits/output guards and, for padding, physical C coverage/guards, copied inputs and zero padding. A numerical failure remains invalid. Exact-recipe/FP64/repeated-reference/trace diagnostics never replace the oracle.
7. Reject invalid values, alignment, shape, dtype, aliases and storage. Independently require a same-shape aligned noncontiguous input to fail specifically at strides and its contiguous copy to pass.
8. Graph-v1 measures the **entire logical candidate call**, including every pad zero/copy, physical kernel and crop-copy when configured. Five warmups,20 calls/capture,30 alternating candidate/declared-reference/PyTorch-out triplets, inputs refreshed outside timing, all outputs checked against logical `A @ W.T`. Workspace setup is separately recorded. This is warmed graph latency, not zero-overhead device time or full-model E2E. Score is the declared logical reference/candidate median (Turbo for aligned tasks, allocating PyTorch for padded tasks); never reuse old single-call or different-contract scores.
9. Separate eager/graph CPU/GPU traces attest one HEIR invocation per logical call, padding/copy operations when applicable, the declared Turbo HIPBLASLt or logical PyTorch reference dispatch, and matching eager/captured multiplicities. Candidate-kernel median refers only to HEIR; kernel-duration sums are separate diagnostics, not total pipeline time. Raw traces remain authoritative. Chrome JSON event-array order is not execution order: validate finite positive durations and finite timestamps, sort GPU kernel events by start timestamp, and retain complete ordered-name comparisons (including duplicates) for module pipelines. Missing/extra/reordered actual kernels must still reject. A later module failure does not erase an already accepted primary profile; the overall result remains ineligible.
10. Exercise installed Turbo `Linear` unchanged forward on2D and3D inputs: `[M/2,2,K]` when M even, otherwise `[M,1,K]`. Strict bound-buffer NT seam, no bias/autograd, poisoned outputs, refreshed capture inputs, seam counts, logical shape/dtype, input/weight bits, guard and restoration checks remain mandatory. Aligned tasks compare with the unmodified module; padded tasks compare the actually executed adapter-installed forward with the logical PyTorch oracle. Record `native_raw_reference_tested=false` for padded tasks: the unadapted raw Turbo path is not claimed supported.
11. Construct genuine Primus→Megatron/TE `PrimusTurboLinear`, real args/initializer, TP1/BF16/no-bias/no-quant/no-split-wgrad. Test its actual adapter-installed `(output,None)` logical ABI and dispatch without fake main_grad, process groups or forward replacement. The comparator is the unmodified module for aligned tasks and the logical PyTorch oracle for padded tasks; preserve that distinction explicitly rather than claiming an unexecuted native reference passed. This is inference-layer coverage, not full-model/training or genuine Primus graph-capture qualification.

`eligible=true` means the selected logical contract passed these required **experimental and conditional IR-proof** gates. `machine_verified=false`. The Nat bridge excludes subtraction and reversed slot order; unsupported/unproved bindings never receive proof credit. Conditional synchronization assumes completed uniform epochs, ordered issue/control returns, class-specific zero drains and full barriers. It does not prove emitted ISA ordering, memory values, hazards, termination, deadlock freedom, complete race freedom, adapter copies or FP accuracy for all inputs. LLVM's observed reorder is not a proved execution of this model.

All source/proof/object/plan/ELF identities are linked. Errors, Unknown, Timeout and Unsupported retain diagnostics rather than becoming correctness claims. Tests use a task-local deterministic judge; agent prose and profiled counters are not scores. Future campaigns still require a clean committed snapshot, fixed logical workload/protocol and transitive-dependency policy. No automatic commits, candidate promotions, arbitrary-shape claims or global numerical/tile heuristics.
