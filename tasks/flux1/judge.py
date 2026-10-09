from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

BASE = "d94824d37f30bfd9fb7df8ba795511f7a1cf856e"
GBS = 1024
GPUS = 8
SAMPLES_PER_GPU_STEP = GBS // GPUS
TARGET_1N = 100.0
WINDOW_START = 40
WINDOW_END = 240
LOSS_STEPS = list(range(WINDOW_START, WINDOW_END + 1, 10))
RECIPES = {
    "pareto_b": "config_1n_gbs1024_mxfp4_pareto_b_flydsl.sh",
    "zero_bf16": "config_1n_gbs1024_mxfp4_frq19_flydsl.sh",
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
    "data_root is not set",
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


def wall_rate(parsed: dict[str, Any]) -> dict[str, float | int]:
    rows = {row["step"]: row for row in parsed["train"]}
    missing = [step for step in LOSS_STEPS if step not in rows]
    if missing:
        raise ValueError(f"missing fixed-window steps: {missing}")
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


def check_candidate(
    reference: dict[str, Any], candidate: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ref = {row["step"]: row for row in reference["train"]}
    cand = {row["step"]: row for row in candidate["train"]}
    if any(step not in ref or step not in cand for step in LOSS_STEPS):
        raise ValueError("reference and candidate must contain steps 40 through 240")
    differences = [abs(cand[step]["loss"] - ref[step]["loss"]) for step in LOSS_STEPS]
    median_diff = statistics.median(differences)
    p95_diff = sorted(differences)[math.ceil(0.95 * len(differences)) - 1]
    tail = LOSS_STEPS[-5:]
    ref_tail = statistics.mean(ref[step]["loss"] for step in tail)
    cand_tail = statistics.mean(cand[step]["loss"] for step in tail)
    tail_relative = abs(cand_tail - ref_tail) / max(abs(ref_tail), 1e-12)
    reference_rate = wall_rate(reference)
    candidate_rate = wall_rate(candidate)
    throughput = float(candidate_rate["samples_per_gpu_s"])
    reference_throughput = float(reference_rate["samples_per_gpu_s"])
    limits = {
        "median": float(os.environ.get("FLUX1_SHORT_MEDIAN_TOL", "0.01")),
        "p95": float(os.environ.get("FLUX1_SHORT_P95_TOL", "0.03")),
        "tail": float(os.environ.get("FLUX1_SHORT_TAIL_TOL", "0.02")),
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
    projected_global = throughput * 32 * 0.93
    metrics = {
        "one_node_samples_per_gpu_s": throughput,
        "one_node_reference_samples_per_gpu_s": reference_throughput,
        "one_node_throughput_ratio": throughput / reference_throughput,
        "one_node_target": TARGET_1N,
        "one_node_wall_window": candidate_rate,
        "reference_wall_window": reference_rate,
        "short_loss_median_abs": median_diff,
        "short_loss_p95_abs": p95_diff,
        "short_loss_tail_relative": tail_relative,
        "projected_4n_global_samples_s_at_93pct": projected_global,
        "projected_4n_ttq_s_at_8704_at_93pct": 8704 * GBS / projected_global,
        "four_node_ttq_target_s": 2700,
    }
    return checks, metrics


def source_digest(tree: Path) -> tuple[str, str]:
    head = subprocess.run(
        ["git", "-C", str(tree), "rev-parse", "HEAD"],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    digest = hashlib.sha256(head.encode())
    diff = subprocess.run(
        ["git", "-C", str(tree), "diff", "--binary", "HEAD"],
        check=True,
        capture_output=True,
    ).stdout
    digest.update(diff)
    untracked = subprocess.run(
        ["git", "-C", str(tree), "ls-files", "--others", "--exclude-standard", "-z"],
        check=True,
        capture_output=True,
    ).stdout.split(b"\0")
    for raw in sorted(path for path in untracked if path):
        digest.update(raw)
        digest.update((tree / os.fsdecode(raw)).read_bytes())
    return head, digest.hexdigest()


def write_source(path: Path, tree: Path, recipe: str) -> None:
    head, digest = source_digest(tree)
    path.write_text(
        json.dumps(
            {
                "base_commit": BASE,
                "head_commit": head,
                "source_digest": digest,
                "recipe": recipe,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def validate_evidence(directory: Path, config: str) -> dict[str, str]:
    manifest = json.loads((directory / "launch_manifest.json").read_text())
    expected = {
        "nodes": 1,
        "gpus_per_node": GPUS,
        "local_batch_size": 32,
        "gradient_accumulation_steps": 4,
        "global_batch_size": GBS,
    }
    if manifest != expected:
        raise ValueError(f"invalid launch topology: {manifest}; expected {expected}")
    runtime = json.loads((directory / "runtime.json").read_text())
    fields = {"docker_image", "docker_image_id", "node", "config", "cache_seed"}
    if not isinstance(runtime, dict) or set(runtime) != fields:
        raise ValueError(
            "runtime.json must contain exactly docker_image, docker_image_id, "
            "node, config, cache_seed"
        )
    if runtime["config"] != config or not all(
        isinstance(runtime[key], str) and runtime[key] for key in fields
    ):
        raise ValueError("runtime provenance is incomplete or names the wrong config")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", runtime["docker_image_id"]):
        raise ValueError("docker_image_id must be a complete immutable sha256 ID")

    text = "\n".join(path.read_text(errors="replace") for path in logs(directory))
    launches = LAUNCH_RE.findall(text)
    expected_launch = [(config, "1", "32", "4", str(GBS))]
    if sorted(set(launches)) != expected_launch:
        raise ValueError(
            f"actual launcher topology is invalid: {sorted(set(launches))}"
        )
    runtimes = RUNTIME_RE.findall(text)
    expected_runtime = [(runtime["docker_image"], runtime["cache_seed"])]
    if sorted(set(runtimes)) != expected_runtime:
        raise ValueError(f"actual launcher runtime is invalid: {sorted(set(runtimes))}")
    return runtime


def unavailable(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in UNAVAILABLE)


def run_phase(
    tree: Path, root: Path, phase: str, recipe: str, profile: bool = False
) -> tuple[str, str, Path]:
    directory = root / phase
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    config = RECIPES[recipe]
    write_source(directory / "source.json", tree, recipe)
    env = {
        **os.environ,
        "FLUX1_PHASE": phase,
        "FLUX1_TREE": str(tree),
        "FLUX1_RECIPE": recipe,
        "FLUX_CONFIG": config,
        "OUTPUT_ROOT": str(directory),
        "OUTPUT_DIR": "/output/flux1",
        "NNODES": "1",
        "GPUS_PER_NODE": str(GPUS),
        "LOCAL_BATCH_SIZE": "32",
        "GRADIENT_ACCUMULATION_STEPS": "4",
        "GLOBAL_BATCH_SIZE": str(GBS),
        "MAX_STEPS": "40" if profile else str(WINDOW_END),
        "SAVE_STRATEGY": "none",
        "MLPERF_ENABLE": "false",
        "MLPERF_CLEAR_CACHES": "false",
        "LOG_FREQ": "10",
        "SEED": "10007",
        "PROFILE": "true" if profile else "false",
        "PROFILE_RANK": "0",
        "PROFILE_WAIT_STEPS": "20",
        "PROFILE_WARMUP_STEPS": "2",
        "PROFILE_ACTIVE_STEPS": "5",
    }
    runner = os.environ.get("FLUX1_RUNNER")
    if runner:
        command = shlex.split(runner)
    else:
        image = os.environ.get("FLUX1_DOCKER_IMAGE", "")
        cache = os.environ.get("FLUX1_CACHE_SEED", "")
        if not image or not cache:
            return (
                "resource_wait",
                "set FLUX1_DOCKER_IMAGE and FLUX1_CACHE_SEED",
                directory,
            )
        env.update({"DOCKER_IMAGE": image, "TORCHINDUCTOR_CACHE_SEED": cache})
        command = ["bash", str(tree / "examples/mlperf/flux1/run_with_docker.sh")]
    timeout = int(os.environ.get("FLUX1_PHASE_TIMEOUT", "3600"))
    try:
        completed = subprocess.run(
            command,
            cwd=tree,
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
        return status, f"{phase} launcher exited {completed.returncode}", directory
    if not runner:
        image_id = subprocess.run(
            ["docker", "image", "inspect", "-f", "{{.Id}}", env["DOCKER_IMAGE"]],
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()
        (directory / "launch_manifest.json").write_text(
            json.dumps(
                {
                    "nodes": 1,
                    "gpus_per_node": GPUS,
                    "local_batch_size": 32,
                    "gradient_accumulation_steps": 4,
                    "global_batch_size": GBS,
                },
                sort_keys=True,
            )
            + "\n"
        )
        (directory / "runtime.json").write_text(
            json.dumps(
                {
                    "docker_image": env["DOCKER_IMAGE"],
                    "docker_image_id": image_id,
                    "node": os.uname().nodename,
                    "config": config,
                    "cache_seed": env["TORCHINDUCTOR_CACHE_SEED"],
                },
                sort_keys=True,
            )
            + "\n"
        )
    try:
        validate_evidence(directory, config)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return "error", f"experiment evidence error: {exc}", directory
    return "ok", "", directory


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
    args = parser.parse_args()
    candidate, output = args.candidate.resolve(), args.output.resolve()
    root = output.parent / "flux1"
    root.mkdir(parents=True, exist_ok=True)
    artifacts: list[str] = []
    recipe = os.environ.get("FLUX1_RECIPE", "pareto_b")
    if recipe not in RECIPES:
        write_json(
            output, result("error", f"unknown FLUX1_RECIPE: {recipe}", artifacts)
        )
        return 0
    try:
        with tempfile.TemporaryDirectory(prefix="flux1-reference-") as temporary:
            reference = Path(temporary) / "tree"
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(candidate),
                    "worktree",
                    "add",
                    "--detach",
                    str(reference),
                    BASE,
                ],
                check=True,
                text=True,
                capture_output=True,
            )
            try:
                status, reason, reference_dir = run_phase(
                    reference, root, "reference", recipe
                )
                if status != "ok":
                    write_json(
                        output, result(status, f"reference: {reason}", artifacts)
                    )
                    return 0
                status, reason, candidate_dir = run_phase(
                    candidate, root, "candidate", recipe
                )
                if status != "ok":
                    write_json(output, result(status, reason, artifacts))
                    return 0
            finally:
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(candidate),
                        "worktree",
                        "remove",
                        "--force",
                        str(reference),
                    ],
                    check=False,
                    text=True,
                    capture_output=True,
                )
        reference_runtime = validate_evidence(reference_dir, RECIPES[recipe])
        candidate_runtime = validate_evidence(candidate_dir, RECIPES[recipe])
        invariants = ("docker_image_id", "node", "config", "cache_seed")
        if any(reference_runtime[key] != candidate_runtime[key] for key in invariants):
            raise ValueError("reference and candidate runtime provenance differ")
        reference_logs, candidate_logs = logs(reference_dir), logs(candidate_dir)
        artifacts.extend(str(path) for path in [*reference_logs, *candidate_logs])
        artifacts.extend(
            str(directory / name)
            for directory in (reference_dir, candidate_dir)
            for name in ("source.json", "launch_manifest.json", "runtime.json")
        )
        checks, metrics = check_candidate(
            parse_logs(reference_logs), parse_logs(candidate_logs)
        )
        metrics["recipe"] = recipe
        if not all(check["passed"] for check in checks):
            write_json(
                output,
                result(
                    "invalid",
                    "one-node loss or throughput gate failed",
                    artifacts,
                    checks=checks,
                    metrics=metrics,
                ),
            )
            return 0

        profile = {"status": "skipped", "summary": "set FLUX1_ENABLE_PROFILE=1"}
        if os.environ.get("FLUX1_ENABLE_PROFILE", "0") == "1":
            status, reason, profile_dir = run_phase(
                candidate, root, "profile", recipe, profile=True
            )
            traces = sorted(profile_dir.rglob("*.pt.trace.json")) + sorted(
                profile_dir.rglob("*.pt.trace.json.gz")
            )
            if status == "ok" and len(traces) == 1:
                spec = importlib.util.spec_from_file_location(
                    "_flux1_profile", Path(__file__).with_name("profile_adapter.py")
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
                    "status": "resource_wait" if status == "resource_wait" else "error",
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
                f"{recipe}: 1N wall rate="
                f"{metrics['one_node_samples_per_gpu_s']:.2f} samples/GPU/s",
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
