from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

BASE = "e2d9f1d7285f3e77e9f02bdc2ad802f9322ab5f0"
GBS = 1024
GPUS = 8
SAMPLES_PER_GPU_STEP = GBS // GPUS
TARGET_1N = 100.0
WINDOW_START = 40
WINDOW_END = 240
LOSS_STEPS = list(range(WINDOW_START, WINDOW_END + 1, 10))
KERNEL_SHAPES = {
    (8192, 9216, 3072),
    (8192, 3072, 3072),
    (8192, 12288, 3072),
    (8192, 3072, 12288),
    (16384, 21504, 3072),
    (16384, 3072, 15360),
}
TIME_RE = re.compile(r"^(\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:\.\d+)?)")
TRAIN_RE = re.compile(
    r"\bstep=(\d+)\s+loss=([-+0-9.eE]+).*?\bstep_time=([-+0-9.eE]+)s"
    r".*?\bthroughput=([-+0-9.eE]+)samples/gpu/s"
)
LAUNCH_RE = re.compile(
    r"\[flux1\]\s+config=(\S+)\s+nnodes=(\d+)\s+mbs=(\d+)\s+ga=(\d+)\s+gbs=(\d+)"
)
RUNTIME_RE = re.compile(r"\[flux1-runtime\]\s+image=(\S+)\s+cache=(\S+)")
UNAVAILABLE = (
    "temporarily unavailable",
    "allocation unavailable",
    "dataset unavailable",
    "docker daemon",
    "image pull",
    "no gpu",
    "no rocm device",
    "node unavailable",
    "connection refused",
    "no route to host",
    "connection timed out",
)


def finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"invalid {name}: {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {name}: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"non-finite {name}")
    return number


def parse_logs(paths: list[Path]) -> dict[str, Any]:
    rows: dict[int, dict[str, Any]] = {}
    for path in paths:
        for line in path.read_text(errors="replace").splitlines():
            match = TRAIN_RE.search(line)
            if not match:
                continue
            stamp = TIME_RE.match(line)
            if not stamp:
                raise ValueError(f"training row lacks an ISO timestamp: {path}")
            step = int(match.group(1))
            row = {
                "step": step,
                "loss": finite(match.group(2), "loss"),
                "step_time_s": finite(match.group(3), "step time"),
                "samples_per_gpu_s": finite(match.group(4), "throughput"),
                "timestamp": datetime.fromisoformat(stamp.group(1)).timestamp(),
            }
            if step in rows and rows[step] != row:
                raise ValueError(f"conflicting training step {step}")
            rows[step] = row
    return {"train": [rows[step] for step in sorted(rows)]}


def wall_rate(rows: dict[int, dict[str, Any]]) -> dict[str, float | int]:
    elapsed = rows[WINDOW_END]["timestamp"] - rows[WINDOW_START]["timestamp"]
    if elapsed <= 0:
        raise ValueError("non-positive fixed-window duration")
    samples = (WINDOW_END - WINDOW_START) * SAMPLES_PER_GPU_STEP
    logged = [rows[step]["samples_per_gpu_s"] for step in LOSS_STEPS]
    return {
        "start_step": WINDOW_START,
        "end_step": WINDOW_END,
        "samples_per_gpu": samples,
        "elapsed_s": elapsed,
        "samples_per_gpu_s": samples / elapsed,
        "logged_window_median": statistics.median(logged),
    }


def check_short(
    reference: dict[str, Any], candidate: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ref = {row["step"]: row for row in reference["train"]}
    cand = {row["step"]: row for row in candidate["train"]}
    if any(step not in ref or step not in cand for step in LOSS_STEPS):
        raise ValueError("short runs must contain steps 40 through 240")
    differences = [abs(cand[step]["loss"] - ref[step]["loss"]) for step in LOSS_STEPS]
    median_diff = statistics.median(differences)
    p95_diff = sorted(differences)[math.ceil(0.95 * len(differences)) - 1]
    tail = LOSS_STEPS[-5:]
    ref_tail = statistics.mean(ref[step]["loss"] for step in tail)
    cand_tail = statistics.mean(cand[step]["loss"] for step in tail)
    tail_relative = abs(cand_tail - ref_tail) / max(abs(ref_tail), 1e-12)
    reference_rate = wall_rate(ref)
    candidate_rate = wall_rate(cand)
    reference_throughput = float(reference_rate["samples_per_gpu_s"])
    throughput = float(candidate_rate["samples_per_gpu_s"])
    limits = {
        "median": float(os.environ.get("FLUX1_MXFP4_SHORT_MEDIAN_TOL", "0.01")),
        "p95": float(os.environ.get("FLUX1_MXFP4_SHORT_P95_TOL", "0.03")),
        "tail": float(os.environ.get("FLUX1_MXFP4_SHORT_TAIL_TOL", "0.02")),
    }
    checks = [
        {
            "name": "short_loss_parity",
            "passed": median_diff <= limits["median"]
            and p95_diff <= limits["p95"]
            and tail_relative <= limits["tail"],
            "detail": (
                f"median={median_diff:.6g}, p95={p95_diff:.6g}, "
                f"tail={tail_relative:.6g}"
            ),
        },
        {
            "name": "one_node_nonregression",
            "passed": throughput >= 0.99 * reference_throughput,
            "detail": (
                f"candidate={throughput:.4f}, reference={reference_throughput:.4f}"
            ),
        },
    ]
    return checks, {
        "one_node_samples_per_gpu_s": throughput,
        "one_node_reference_samples_per_gpu_s": reference_throughput,
        "one_node_throughput_ratio": throughput / reference_throughput,
        "one_node_target": TARGET_1N,
        "one_node_wall_window": candidate_rate,
        "reference_wall_window": reference_rate,
        "short_loss_median_abs": median_diff,
        "short_loss_p95_abs": p95_diff,
        "short_loss_tail_relative": tail_relative,
    }


def load_kernel_metrics(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or raw.get("correct") is not True:
        raise ValueError("kernel correctness failed")
    baseline = finite(raw.get("baseline_weighted_ms"), "baseline kernel time")
    candidate = finite(raw.get("candidate_weighted_ms"), "candidate kernel time")
    shapes = raw.get("shapes")
    if baseline <= 0 or candidate <= 0 or not isinstance(shapes, list):
        raise ValueError("kernel metrics are incomplete")
    keys = [tuple(row.get("shape", ())) for row in shapes if isinstance(row, dict)]
    if (
        len(keys) != len(shapes)
        or set(keys) != KERNEL_SHAPES
        or len(keys) != len(set(keys))
        or not all(row.get("passed") is True for row in shapes)
    ):
        raise ValueError("kernel metrics must pass exactly six production shapes")
    speedup = baseline / candidate
    checks = [
        {"name": "kernel_correctness", "passed": True},
        {
            "name": "kernel_nonregression",
            "passed": speedup >= 0.995,
            "detail": f"weighted speedup={speedup:.6f}",
        },
    ]
    return checks, {
        "kernel_baseline_weighted_ms": baseline,
        "kernel_candidate_weighted_ms": candidate,
        "kernel_weighted_speedup": speedup,
        "kernel_shape_count": len(shapes),
    }


def validate_runtime(directory: Path) -> dict[str, str]:
    expected = {
        "nodes": 1,
        "gpus_per_node": GPUS,
        "local_batch_size": 32,
        "gradient_accumulation_steps": 4,
        "global_batch_size": GBS,
    }
    manifest = json.loads((directory / "launch_manifest.json").read_text())
    if manifest != expected:
        raise ValueError(f"invalid launch topology: {manifest}; expected {expected}")
    runtime = json.loads((directory / "runtime.json").read_text())
    required = {
        "primus_base_commit",
        "omniflow_commit",
        "base_image",
        "base_image_id",
        "docker_image",
        "docker_image_id",
        "primus_source_digest",
        "node",
        "config",
        "cache_seed",
    }
    if not isinstance(runtime, dict) or set(runtime) != required:
        raise ValueError("runtime.json has unexpected fields")
    if not all(isinstance(value, str) and value for value in runtime.values()):
        raise ValueError("runtime.json contains an empty or non-string value")
    if runtime["primus_base_commit"] != BASE:
        raise ValueError("runtime.json names the wrong Primus base")
    if runtime["config"] != "config_1n_gbs1024_mxfp4_pareto_b_flydsl.sh":
        raise ValueError("runtime.json names the wrong workload config")
    for field in ("base_image_id", "docker_image_id"):
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", runtime[field]):
            raise ValueError(f"{field} is not a complete immutable sha256 ID")
    if not re.fullmatch(r"[0-9a-f]{64}", runtime["primus_source_digest"]):
        raise ValueError("runtime.json has an invalid Primus source digest")
    text = "\n".join(path.read_text(errors="replace") for path in logs(directory))
    launches = LAUNCH_RE.findall(text)
    expected_launch = [(runtime["config"], "1", "32", "4", str(GBS))]
    if sorted(set(launches)) != expected_launch:
        raise ValueError(
            f"actual launcher topology is invalid: {sorted(set(launches))}"
        )
    runtimes = RUNTIME_RE.findall(text)
    expected_runtime = [(runtime["docker_image"], runtime["cache_seed"])]
    if sorted(set(runtimes)) != expected_runtime:
        raise ValueError(f"actual launcher runtime is invalid: {sorted(set(runtimes))}")
    return runtime


def validate_kernel_runtime(directory: Path) -> None:
    runtime = json.loads((directory / "kernel_runtime.json").read_text())
    required = {
        "primus_base_commit",
        "omniflow_commit",
        "base_image",
        "base_image_id",
        "baseline_child_image",
        "baseline_child_image_id",
        "baseline_source_digest",
        "candidate_child_image",
        "candidate_child_image_id",
        "candidate_source_digest",
        "node",
    }
    if not isinstance(runtime, dict) or set(runtime) != required:
        raise ValueError("kernel_runtime.json has unexpected fields")
    if not all(isinstance(value, str) and value for value in runtime.values()):
        raise ValueError("kernel_runtime.json contains an empty or non-string value")
    if runtime["primus_base_commit"] != BASE:
        raise ValueError("kernel runtime names the wrong Primus base")
    for field in (
        "base_image_id",
        "baseline_child_image_id",
        "candidate_child_image_id",
    ):
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", runtime[field]):
            raise ValueError(f"{field} is not a complete immutable sha256 ID")
    for field in ("baseline_source_digest", "candidate_source_digest"):
        if not re.fullmatch(r"[0-9a-f]{64}", runtime[field]):
            raise ValueError(f"{field} is not a complete source digest")


def unavailable(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in UNAVAILABLE)


def run_phase(
    candidate: Path, baseline: Path, root: Path, phase: str, runner: str
) -> tuple[str, str, Path]:
    directory = root / phase
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    env = {
        **os.environ,
        "FLUX1_MXFP4_PHASE": phase,
        "FLUX1_MXFP4_CANDIDATE": str(candidate),
        "FLUX1_MXFP4_BASELINE": str(baseline),
        "FLUX1_MXFP4_BASE_COMMIT": BASE,
        "OUTPUT_ROOT": str(directory),
        "NNODES": "1",
        "GPUS_PER_NODE": str(GPUS),
        "LOCAL_BATCH_SIZE": "32",
        "GRADIENT_ACCUMULATION_STEPS": "4",
        "GLOBAL_BATCH_SIZE": str(GBS),
    }
    timeout = int(os.environ.get(f"FLUX1_MXFP4_{phase.upper()}_TIMEOUT", "3600"))
    try:
        completed = subprocess.run(
            shlex.split(os.environ.get("FLUX1_MXFP4_RUNNER", runner)),
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return "resource_wait", f"{type(exc).__name__}: {exc}", directory
    (directory / "launcher.log").write_text(completed.stdout)
    if completed.returncode:
        status = "resource_wait" if unavailable(completed.stdout) else "invalid"
        return status, f"{phase} runner exited {completed.returncode}", directory
    try:
        if phase == "kernel":
            validate_kernel_runtime(directory)
        else:
            validate_runtime(directory)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return "error", f"runtime evidence error: {exc}", directory
    return "ok", "", directory


def extract_baseline(candidate: Path, destination: Path) -> None:
    archive = destination.with_suffix(".tar")
    with archive.open("wb") as handle:
        subprocess.run(
            ["git", "-C", str(candidate), "archive", "--format=tar", BASE],
            stdout=handle,
            stderr=subprocess.PIPE,
            check=True,
        )
    destination.mkdir()
    with tarfile.open(archive) as handle:
        handle.extractall(destination, filter="data")
    archive.unlink()


def logs(directory: Path) -> list[Path]:
    return sorted(path for path in directory.rglob("*.log") if path.is_file())


def result(
    status: str, summary: str, artifacts: list[str], **extra: Any
) -> dict[str, Any]:
    payload = {
        "status": status,
        "eligible": status == "ok",
        "score": None,
        "metrics": {},
        "checks": [],
        "artifacts": artifacts,
        "profile": {"status": "skipped", "summary": "not requested"},
        "summary": summary,
    }
    payload.update(extra)
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--kernel-bench", type=Path, required=True)
    args = parser.parse_args()
    candidate, output = args.candidate.resolve(), args.output.resolve()
    runner = shlex.join(
        [sys.executable, str(args.runner), "--kernel-bench", str(args.kernel_bench)]
    )
    root = output.parent / "flux1-mxfp4"
    root.mkdir(parents=True, exist_ok=True)
    artifacts: list[str] = []
    try:
        with tempfile.TemporaryDirectory(
            prefix="flux1-mxfp4-base-", dir=root
        ) as temporary:
            baseline = Path(temporary) / "tree"
            extract_baseline(candidate, baseline)

            status, reason, kernel_dir = run_phase(
                candidate, baseline, root, "kernel", runner
            )
            if status != "ok":
                write_json(output, result(status, reason, artifacts))
                return 0
            kernel_path = kernel_dir / "kernel_metrics.json"
            kernel_checks, kernel_metrics = load_kernel_metrics(kernel_path)
            artifacts.extend(
                (str(kernel_path), str(kernel_dir / "kernel_runtime.json"))
            )
            if not all(check["passed"] for check in kernel_checks):
                write_json(
                    output,
                    result(
                        "invalid",
                        "kernel gate failed",
                        artifacts,
                        checks=kernel_checks,
                        metrics=kernel_metrics,
                    ),
                )
                return 0

            status, reason, reference_dir = run_phase(
                candidate, baseline, root, "short_reference", runner
            )
            if status != "ok":
                write_json(
                    output,
                    result(
                        status,
                        reason,
                        artifacts,
                        checks=kernel_checks,
                        metrics=kernel_metrics,
                    ),
                )
                return 0
            status, reason, candidate_dir = run_phase(
                candidate, baseline, root, "short_candidate", runner
            )
            if status != "ok":
                write_json(
                    output,
                    result(
                        status,
                        reason,
                        artifacts,
                        checks=kernel_checks,
                        metrics=kernel_metrics,
                    ),
                )
                return 0

            reference_runtime = validate_runtime(reference_dir)
            candidate_runtime = validate_runtime(candidate_dir)
            invariants = (
                "omniflow_commit",
                "base_image_id",
                "node",
                "config",
                "cache_seed",
            )
            if any(
                reference_runtime[key] != candidate_runtime[key] for key in invariants
            ):
                raise ValueError("reference and candidate runtime provenance differ")
            reference_logs, candidate_logs = logs(reference_dir), logs(candidate_dir)
            artifacts.extend(str(path) for path in [*reference_logs, *candidate_logs])
            artifacts.extend(
                str(path)
                for path in (
                    reference_dir / "launch_manifest.json",
                    reference_dir / "runtime.json",
                    candidate_dir / "launch_manifest.json",
                    candidate_dir / "runtime.json",
                )
            )
            short_checks, short_metrics = check_short(
                parse_logs(reference_logs), parse_logs(candidate_logs)
            )
            checks = [*kernel_checks, *short_checks]
            metrics = {**kernel_metrics, **short_metrics}
            if not all(check["passed"] for check in short_checks):
                write_json(
                    output,
                    result(
                        "invalid",
                        "one-node gate failed",
                        artifacts,
                        checks=checks,
                        metrics=metrics,
                    ),
                )
                return 0

            profile = {
                "status": "skipped",
                "summary": "set FLUX1_MXFP4_ENABLE_PROFILE=1",
            }
            if os.environ.get("FLUX1_MXFP4_ENABLE_PROFILE", "0") == "1":
                status, reason, profile_dir = run_phase(
                    candidate, baseline, root, "profile", runner
                )
                traces = sorted(profile_dir.rglob("*.pt.trace.json")) + sorted(
                    profile_dir.rglob("*.pt.trace.json.gz")
                )
                if status == "ok" and len(traces) == 1:
                    spec = importlib.util.spec_from_file_location(
                        "_flux1_mxfp4_profile",
                        Path(__file__).with_name("profile_adapter.py"),
                    )
                    if spec is None or spec.loader is None:
                        raise ImportError("cannot load profile adapter")
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    summary_path = profile_dir / "profile_summary.json"
                    summary = module.write_profile(traces[0], summary_path)
                    artifacts.extend((str(traces[0]), str(summary_path)))
                    profile = {
                        "status": "ok",
                        "metrics": summary["counts"],
                        "artifacts": [str(summary_path)],
                        "summary": "rank-0 trace",
                    }
                else:
                    profile = {
                        "status": "resource_wait"
                        if status == "resource_wait"
                        else "error",
                        "summary": reason
                        or f"expected one rank-0 trace, got {len(traces)}",
                    }

            score = float(metrics["one_node_samples_per_gpu_s"]) / TARGET_1N
            metrics["one_node_target_progress"] = score
            metrics["one_node_target_met"] = score >= 1.0
            write_json(
                output,
                result(
                    "ok",
                    f"1N wall rate={metrics['one_node_samples_per_gpu_s']:.2f} "
                    "samples/GPU/s",
                    artifacts,
                    score=score,
                    checks=checks,
                    metrics=metrics,
                    profile=profile,
                ),
            )
    except (
        OSError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
        subprocess.CalledProcessError,
    ) as exc:
        write_json(
            output,
            result(
                "error",
                f"judge failure: {type(exc).__name__}: {exc}",
                artifacts,
                profile={"status": "error", "summary": str(exc)},
            ),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
