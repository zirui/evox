from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

BASE = "84e0457157bd077561cb34e3cb526aeaa28635f2"
KERNEL = "primus_turbo/flydsl/gemm/gemm_mxfp4_kernel.py"
# Each all-FP4 pass has weight 38. Three dimensions occur in two passes and
# therefore have merged weight 76. The fixed scoring scope totals 684 calls.
SHAPES = [
    (16384, 21504, 3072, 38, "P0 single-up forward"),
    (21504, 3072, 16384, 38, "P0 single-up wgrad"),
    (16384, 3072, 21504, 38, "P0 single-up dgrad"),
    (16384, 15360, 3072, 38, "P0 single-down dgrad"),
    (3072, 15360, 16384, 38, "P0 single-down wgrad"),
    (16384, 3072, 15360, 38, "P0 single-down forward"),
    (8192, 3072, 12288, 76, "P1 double MLP-down / MLP-up dgrad"),
    (8192, 12288, 3072, 76, "P1 double MLP-up / MLP-down dgrad"),
    (8192, 9216, 3072, 38, "P1 double QKV forward"),
    (12288, 3072, 8192, 38, "P1 double MLP-up wgrad"),
    (3072, 12288, 8192, 38, "P1 double MLP-down wgrad"),
    (8192, 3072, 9216, 38, "P2 double QKV dgrad"),
    (9216, 3072, 8192, 38, "P2 double QKV wgrad"),
    (8192, 3072, 3072, 76, "P2 attention projection forward / dgrad"),
    (3072, 3072, 8192, 38, "P2 attention projection wgrad"),
]
assert len(SHAPES) == len({shape[:3] for shape in SHAPES}) == 15
assert sum(shape[3] for shape in SHAPES) == 684
PROFILE_SHAPE = SHAPES[0][:3]
COUNTERS = [
    "SQ_WAVES", "SQ_INSTS_VALU", "SQ_INSTS_SALU", "SQ_INSTS_MFMA",
    "SQ_INSTS_VMEM_RD", "SQ_INSTS_VMEM_WR", "SQ_INSTS_LDS", "TCC_HIT", "TCC_MISS",
]


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def unavailable(text: str) -> bool:
    text = text.lower()
    return any(word in text for word in (
        "no module named", "not found", "no such file", "no gpu", "no cuda",
        "hip error", "invalid device", "driver", "gfx950 gpu required", "out of memory",
        "cannot import", "shared object", "undefined symbol", "flydsl", "rocprof",
    ))


def worker(repo: Path, output: Path, only_shape: tuple[int, int, int] | None, profile: bool) -> int:
    try:
        import torch

        # Bind measurement primitives before loading candidate source.
        cuda_event = torch.cuda.Event
        cuda_sync = torch.cuda.synchronize
        randint = torch.randint
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA/ROCm GPU available")
        props = torch.cuda.get_device_properties(0)
        arch = getattr(props, "gcnArchName", "")
        if arch and "gfx950" not in arch:
            raise RuntimeError(f"gfx950 GPU required, found {arch}")
        if not hasattr(torch, "float8_e8m0fnu"):
            raise RuntimeError("torch.float8_e8m0fnu is unavailable")
        from primus_turbo.pytorch.core.low_precision import float4_e2m1fn_x2

        # Keep the image-installed Primus package (including its built _C
        # extension) and replace only the task's kernel module.
        kernel_path = repo / KERNEL
        module_name = f"_evox_mxfp4_{hashlib.sha256(str(repo).encode()).hexdigest()[:12]}"
        spec = importlib.util.spec_from_file_location(module_name, kernel_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load candidate kernel: {kernel_path}")
        kernel_module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = kernel_module
        spec.loader.exec_module(kernel_module)
        gemm_mxfp4_flydsl_kernel = kernel_module.gemm_mxfp4_flydsl_kernel

        selected = [s for s in SHAPES if only_shape is None or s[:3] == only_shape]
        rows = []
        for m, n, k, calls, name in selected:
            def make_inputs(pool: int):
                generator = torch.Generator(device="cuda")
                generator.manual_seed(1701 + m + 3 * n + 7 * k + 1000003 * pool)
                a_raw = randint(0, 256, (m, k // 2), dtype=torch.uint8, device="cuda", generator=generator)
                b_raw = randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=generator)
                # Bounded, nonuniform E8M0 exponents exercise every scale block
                # without driving long reductions outside BF16 range.
                as_raw = randint(124, 131, (m, k // 32), dtype=torch.uint8, device="cuda", generator=generator)
                bs_raw = randint(124, 131, (n, k // 32), dtype=torch.uint8, device="cuda", generator=generator)
                return (
                    a_raw.view(float4_e2m1fn_x2), as_raw.view(torch.float8_e8m0fnu),
                    b_raw.view(float4_e2m1fn_x2), bs_raw.view(torch.float8_e8m0fnu),
                )

            warm_pools = [make_inputs(pool) for pool in range(2)]
            timed_pools = [make_inputs(10 + pool) for pool in range(4)]
            unseen_pool = make_inputs(99)
            fixed_pools = [*warm_pools, unseen_pool]
            fixed_snapshots = [[tensor.view(torch.uint8).clone() for tensor in pool] for pool in fixed_pools]
            levels = torch.tensor(
                [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                 -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device="cuda",
            )

            def run(pool):
                a, a_scale, b, b_scale = pool
                return gemm_mxfp4_flydsl_kernel(a, a_scale, b, b_scale)

            def reference_check(result, pool, count: int, seed: int):
                a, a_scale, b, b_scale = pool
                flat = result.reshape(-1)
                generator = torch.Generator(device="cuda")
                generator.manual_seed(seed)
                positions = randint(0, flat.numel(), (count,), device="cuda", generator=generator)
                sample = flat[positions].float()
                rows, cols = positions // n, positions % n
                packed_a = a.view(torch.uint8)[rows]
                packed_b = b.view(torch.uint8)[cols]
                raw_a = torch.empty((count, k), dtype=torch.uint8, device="cuda")
                raw_b = torch.empty_like(raw_a)
                raw_a[:, 0::2], raw_a[:, 1::2] = packed_a & 15, packed_a >> 4
                raw_b[:, 0::2], raw_b[:, 1::2] = packed_b & 15, packed_b >> 4
                scale_a = torch.exp2((a_scale.view(torch.uint8)[rows].int() - 127).float())
                scale_b = torch.exp2((b_scale.view(torch.uint8)[cols].int() - 127).float())
                value_a = levels[raw_a.long()] * scale_a.repeat_interleave(32, dim=1)
                value_b = levels[raw_b.long()] * scale_b.repeat_interleave(32, dim=1)
                reference = (value_a * value_b).sum(dim=1)
                contract = result.shape == (m, n) and result.dtype == torch.bfloat16 and result.device == a.device
                return positions, sample, bool(contract and torch.isfinite(result).all()
                                               and torch.allclose(sample, reference, rtol=1e-2, atol=2.0))

            for repeat in range(3 if profile else 6):
                run(warm_pools[repeat % 2])
            cuda_sync()
            batches = 1 if profile else 7
            iterations = 2 if profile else 4
            times = []
            timed_results_valid = True
            for batch in range(batches):
                # Change every timed scale tensor before each batch. Each pointer is
                # called once per batch, so a pointer-result cache cannot enter timing.
                for pool in timed_pools:
                    for scale in (pool[1], pool[3]):
                        raw = scale.view(torch.uint8)
                        raw.copy_(torch.where(raw == 130, 124, raw + 1))
                timed_snapshots = [[tensor.view(torch.uint8).clone() for tensor in pool] for pool in timed_pools]
                timed_results = []
                start = cuda_event(enable_timing=True)
                end = cuda_event(enable_timing=True)
                start.record()
                for repeat in range(iterations):
                    timed_results.append((run(timed_pools[repeat]), timed_pools[repeat]))
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) / iterations)
                # Retain all outputs until every timed call has passed an
                # independent scaled reference and input-mutation check.
                for repeat, (timed_result, pool) in enumerate(timed_results):
                    _, _, valid = reference_check(timed_result, pool, 8, 700001 + 97 * batch + repeat)
                    unchanged = all(torch.equal(tensor.view(torch.uint8), saved)
                                    for tensor, saved in zip(pool, timed_snapshots[repeat]))
                    timed_results_valid &= valid and unchanged

            result = run(unseen_pool)
            cuda_sync()
            a, a_scale, b, b_scale = unseen_pool
            flat = result.reshape(-1)
            positions, sample, reference_ok = reference_check(
                result, unseen_pool, 4096, 99173 + m + 11 * n + 101 * k
            )
            inputs_unchanged = all(
                torch.equal(tensor.view(torch.uint8), saved)
                for pool, saved_pool in zip(fixed_pools, fixed_snapshots)
                for tensor, saved in zip(pool, saved_pool)
            )
            contract_ok = (
                result.shape == (m, n) and result.dtype == torch.bfloat16
                and result.device == a.device and inputs_unchanged and timed_results_valid
            )
            projections = [float(flat[offset::4099].float().sum().item()) for offset in (17, 911, 2053, 4001)]
            rows.append({
                "shape": [m, n, k], "name": name, "calls": calls,
                "latency_ms": statistics.median(times), "samples": sample.cpu().tolist(),
                "projections": projections, "finite": bool(torch.isfinite(result).all().item()),
                "reference_ok": reference_ok, "contract_ok": contract_ok,
                "inputs_unchanged": inputs_unchanged, "timed_results_valid": timed_results_valid,
                "sum": float(result.float().sum().item()),
                "abs_sum": float(result.float().abs().sum().item()),
                "square_sum": float(result.float().square().sum().item()),
            })
            del warm_pools, timed_pools, unseen_pool, fixed_snapshots, timed_results
            del result, flat, positions, sample
        write_json(output, {"status": "ok", "rows": rows})
    except Exception as exc:  # worker failures are classified by the task-owned parent
        write_json(output, {"status": "error", "reason": f"{type(exc).__name__}: {exc}"})
    return 0


def run_worker(repo: Path, out: Path, log: Path, timeout: int = 1500) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--repo", str(repo), "--output", str(out)]
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    log.write_text(proc.stdout)
    if proc.returncode or not out.exists():
        return {"status": "error", "reason": f"benchmark worker exited {proc.returncode}"}
    return json.loads(out.read_text())


def result_payload(status: str, summary: str, *, artifacts: list[str], profile=None, **extra) -> dict:
    payload = {
        "status": status, "eligible": status == "ok", "score": None,
        "metrics": {}, "checks": [], "artifacts": artifacts,
        "profile": profile or {"status": "skipped", "summary": "not run"}, "summary": summary,
    }
    payload.update(extra)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-archive", type=Path)
    parser.add_argument("--baseline-sha256")
    parser.add_argument("--baseline-error")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--shape", nargs=3, type=int)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.worker:
        return worker(args.repo, args.output, tuple(args.shape) if args.shape else None, args.profile)

    artifacts_dir = args.output.parent / "mxfp4_gemm"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[str] = []
    if args.baseline_error:
        write_json(args.output, result_payload("resource_wait", args.baseline_error, artifacts=[]))
        return 0
    if not args.candidate or not (args.candidate / KERNEL).is_file():
        write_json(args.output, result_payload("invalid", f"candidate kernel missing: {KERNEL}", artifacts=[]))
        return 0
    if not args.baseline_archive or not args.baseline_archive.is_file():
        write_json(args.output, result_payload("resource_wait", "immutable baseline archive missing", artifacts=[]))
        return 0
    digest = hashlib.sha256(args.baseline_archive.read_bytes()).hexdigest()
    if digest != args.baseline_sha256:
        write_json(args.output, result_payload("error", "immutable baseline archive checksum changed", artifacts=[]))
        return 0
    if not shutil.which("rocprofv3"):
        write_json(args.output, result_payload("resource_wait", "rocprofv3 not found", artifacts=[]))
        return 0
    rocprof_root = Path(os.environ.get("ROCPROF_SKILL_ROOT", "/shared_nfs/zirui/code/rocprof-skill"))
    if not (rocprof_root / "helpers/profile_runner.py").is_file():
        write_json(args.output, result_payload("resource_wait", "rocprof-skill helpers not found", artifacts=[]))
        return 0

    try:
        baseline_tmp = tempfile.TemporaryDirectory(prefix="mxfp4-baseline-")
        baseline = Path(baseline_tmp.name)
        with tarfile.open(args.baseline_archive) as archive:
            archive.extractall(baseline)
        baseline_json = artifacts_dir / "baseline.json"
        baseline_result = run_worker(baseline, baseline_json, artifacts_dir / "baseline.log")
        artifacts.extend([str(baseline_json), str(artifacts_dir / "baseline.log")])
    except subprocess.TimeoutExpired:
        write_json(args.output, result_payload("resource_wait", "immutable baseline timed out", artifacts=artifacts))
        return 0
    except (OSError, tarfile.TarError) as exc:
        write_json(args.output, result_payload("resource_wait", f"baseline unavailable: {exc}", artifacts=artifacts))
        return 0
    if baseline_result.get("status") != "ok":
        reason = baseline_result.get("reason", "immutable baseline failed")
        status = "resource_wait" if unavailable(reason) else "error"
        write_json(args.output, result_payload(status, reason, artifacts=artifacts))
        return 0
    baseline_rows = baseline_result.get("rows", [])
    if (
        {tuple(row.get("shape", ())) for row in baseline_rows} != {shape[:3] for shape in SHAPES}
        or not all(row.get("finite") and row.get("reference_ok") and row.get("contract_ok")
                   and row.get("inputs_unchanged") for row in baseline_rows)
    ):
        write_json(args.output, result_payload(
            "error", "immutable baseline failed its correctness contract", artifacts=artifacts,
        ))
        return 0

    candidate_json = artifacts_dir / "candidate.json"
    try:
        candidate_result = run_worker(args.candidate, candidate_json, artifacts_dir / "candidate.log")
    except subprocess.TimeoutExpired:
        write_json(args.output, result_payload("invalid", "candidate benchmark timed out", artifacts=artifacts))
        return 0
    except (OSError, ValueError) as exc:
        write_json(args.output, result_payload("invalid", f"candidate benchmark failed: {exc}", artifacts=artifacts))
        return 0
    finally:
        baseline_tmp.cleanup()
    artifacts.extend([str(candidate_json), str(artifacts_dir / "candidate.log")])
    if candidate_result.get("status") != "ok":
        reason = candidate_result.get("reason", "candidate benchmark failed")
        write_json(args.output, result_payload("invalid", reason, artifacts=artifacts))
        return 0

    base_rows = {tuple(row["shape"]): row for row in baseline_result["rows"]}
    cand_rows = {tuple(row["shape"]): row for row in candidate_result["rows"]}
    correctness = []
    weighted_base = weighted_candidate = 0.0
    for shape in SHAPES:
        key, calls = shape[:3], shape[3]
        base_row, cand_row = base_rows.get(key), cand_rows.get(key)
        passed = bool(
            base_row and cand_row and base_row["finite"] and cand_row["finite"]
            and base_row["reference_ok"] and cand_row["reference_ok"]
            and base_row["contract_ok"] and cand_row["contract_ok"]
            and base_row["inputs_unchanged"] and cand_row["inputs_unchanged"]
            and base_row["timed_results_valid"] and cand_row["timed_results_valid"]
            and math.isfinite(base_row["latency_ms"]) and base_row["latency_ms"] > 0
            and math.isfinite(cand_row["latency_ms"]) and cand_row["latency_ms"] > 0
        )
        if passed:
            for field in ("sum", "abs_sum", "square_sum"):
                passed &= math.isclose(cand_row[field], base_row[field], rel_tol=5e-4, abs_tol=1.0)
            passed &= all(math.isclose(a, b, rel_tol=5e-4, abs_tol=1.0)
                          for a, b in zip(cand_row["projections"], base_row["projections"]))
            if len(cand_row["samples"]) != len(base_row["samples"]):
                passed = False
            else:
                passed &= all(math.isclose(a, b, rel_tol=1e-2, abs_tol=1e-2)
                              for a, b in zip(cand_row["samples"], base_row["samples"]))
        correctness.append({"name": f"correctness_{key}", "passed": passed})
        if passed:
            weighted_base += calls * base_row["latency_ms"]
            weighted_candidate += calls * cand_row["latency_ms"]
    if not all(check["passed"] for check in correctness):
        write_json(args.output, result_payload(
            "invalid", "numerical comparison failed", artifacts=artifacts,
            checks=correctness, metrics={"correct_shapes": sum(c["passed"] for c in correctness)},
        ))
        return 0

    sys.path.insert(0, str(rocprof_root / "helpers"))
    try:
        from profile_runner import run_rocprof_profile
    except ImportError as exc:
        write_json(args.output, result_payload(
            "resource_wait", f"rocprof helper dependency unavailable: {exc}", artifacts=artifacts,
            checks=correctness,
        ))
        return 0

    profile_dir = artifacts_dir / "profile"
    payload = artifacts_dir / "profile_payload.json"
    counter_payload = artifacts_dir / "profile_counter_payload.json"
    profile_cmd = [
        sys.executable, str(Path(__file__).resolve()), "--worker", "--repo", str(args.candidate),
        "--output", str(payload), "--shape", *(str(x) for x in PROFILE_SHAPE), "--profile",
    ]
    counter_cmd = profile_cmd.copy()
    counter_cmd[counter_cmd.index(str(payload))] = str(counter_payload)
    try:
        profile = run_rocprof_profile(
            command=profile_cmd, counter_command=counter_cmd, run_dir=profile_dir,
            tag="mxfp4_gemm_p0", metadata={"task": "mxfp4_gemm", "shape": "16384x21504x3072", "base": BASE[:8]},
            cwd=artifacts_dir, env=os.environ.copy(), counters=COUNTERS, timeout_s=600,
            payload_path=payload, counter_payload_path=counter_payload,
        )
    except subprocess.TimeoutExpired as exc:
        write_json(args.output, result_payload(
            "invalid", f"candidate profile timed out: {exc}", artifacts=artifacts,
            checks=[*correctness, {"name": "rocprof", "passed": False}],
        ))
        return 0
    except OSError as exc:
        profile = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
    profile_path = artifacts_dir / "profile.json"
    write_json(profile_path, profile)
    artifacts.append(str(profile_path))

    def valid_payload(path: Path) -> bool:
        try:
            data = json.loads(path.read_text())
            rows = data.get("rows", [])
            return (
                data.get("status") == "ok" and len(rows) == 1
                and tuple(rows[0].get("shape", ())) == PROFILE_SHAPE
                and rows[0].get("contract_ok") and rows[0].get("reference_ok")
                and rows[0].get("inputs_unchanged") and rows[0].get("timed_results_valid")
            )
        except (OSError, ValueError):
            return False

    payloads_valid = valid_payload(payload) and valid_payload(counter_payload)
    if not payloads_valid:
        write_json(args.output, result_payload(
            "invalid", "candidate rocprof workload payload is missing or invalid", artifacts=artifacts,
            checks=[*correctness, {"name": "rocprof_payloads", "passed": False}],
        ))
        return 0
    profile_ok = (
        profile.get("status") == "ok" and profile.get("analysis_status") == "ok"
        and profile.get("counter_profile", {}).get("status") == "ok"
        and profile.get("metrics", {}).get("profile_top_kernel")
        and profile.get("metrics", {}).get("profile_top_kernel_total_ns") is not None
    )
    if not profile_ok:
        write_json(args.output, result_payload(
            "resource_wait", "required rocprof trace/PMC analysis is unavailable",
            artifacts=artifacts, checks=[*correctness, {"name": "rocprof", "passed": False}],
            profile={"status": "resource_wait", "metrics": profile.get("metrics", {}),
                     "summary": profile.get("reason", "rocprof analysis incomplete")},
        ))
        return 0
    try:
        kernels = json.loads(Path(profile["kernel_summary"]).read_text())
        counter_summary = json.loads(Path(profile["counter_summary"]).read_text())
    except (KeyError, OSError, ValueError):
        kernels, counter_summary = {}, {}

    def is_mxfp4_gemm(name: str) -> bool:
        lowered = name.lower()
        return ("gemm" in lowered and "mxfp4" in lowered) or "kernel_gemm_4w" in lowered

    trace_targets = {name for name in kernels if is_mxfp4_gemm(name)}
    counter_targets = {name for name in counter_summary if is_mxfp4_gemm(name)}
    expected = sorted(trace_targets & counter_targets)
    counters_ok = any(
        all(record.get("counters", {}).get(counter, {}).get("samples", 0) > 0 for counter in COUNTERS)
        for name, record in counter_summary.items() if name in expected
    )
    if not expected or not counters_ok:
        write_json(args.output, result_payload(
            "invalid", "profile lacks matching MXFP4 GEMM trace and requested counter samples",
            artifacts=artifacts, checks=[*correctness, {"name": "mxfp4_profile_dispatch", "passed": False}],
            profile={"status": "error", "metrics": profile.get("metrics", {}),
                     "summary": "target GEMM trace/counter evidence is incomplete"},
        ))
        return 0

    score = weighted_base / weighted_candidate
    metrics = {
        "weighted_baseline_ms": weighted_base, "weighted_candidate_ms": weighted_candidate,
        "weighted_speedup": score, "correct_shapes": len(correctness),
        "baseline_commit": BASE, "shape_count": len(SHAPES), "total_call_weight": 684,
    }
    write_json(args.output, result_payload(
        "ok", f"15 FLUX dimensions passed; weighted speedup={score:.4f}", artifacts=artifacts,
        score=score, metrics=metrics,
        checks=[*correctness, {"name": "rocprof_payloads", "passed": True},
                {"name": "mxfp4_profile_dispatch", "passed": True}],
        profile={"status": "ok", "metrics": {**profile.get("metrics", {}),
                                                "expected_mxfp4_kernels": expected},
                 "artifacts": [profile.get(name) for name in
                               ("analysis_summary", "kernel_summary", "counter_summary", "timeline_summary", "isa_summary")],
                 "summary": "representative P0 trace and PMC reports parsed"},
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
