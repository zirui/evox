from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

RECIPE = "inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
DATASET = "semianalysis_cc_traces_weka_062126"
PHASES = (("short", 1200, 10800), ("full", 3600, 18000))
LOCKED_PROVENANCE = (
    "image_digest", "model_revision", "trace_revision", "runner_sha256",
)


def write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def result(status: str, summary: str, artifacts: list[str], **extra: Any) -> dict[str, Any]:
    payload = {
        "status": status,
        "eligible": False,
        "score": None,
        "metrics": {},
        "checks": [],
        "artifacts": artifacts,
        "profile": {"status": "skipped", "summary": "AgentX export is the task evidence"},
        "summary": summary,
    }
    payload.update(extra)
    return payload


def metric(export: dict[str, Any], name: str, field: str = "avg") -> float:
    value = export.get(name, {}).get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"missing or non-finite {name}.{field}")
    return float(value)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidate, output = args.candidate.resolve(), args.output.resolve()
    root = output.parent / "agentx_mi355x"
    artifacts: list[str] = []
    is_baseline = output.parent.name == "0000"
    baseline: dict[str, Any] | None = None
    if not is_baseline:
        baseline_path = Path(os.environ.get("EVOX_RUN_ROOT", "")) / "trials/0000/result.json"
        try:
            baseline = json.loads(baseline_path.read_text())["metrics"]
            if not all(baseline.get(key) for key in LOCKED_PROVENANCE):
                raise ValueError("baseline provenance is incomplete")
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
            write(output, result("invalid", f"cannot lock baseline provenance: {exc}", artifacts))
            return 0
    runner_text = os.environ.get("EVOX_AGENTX_RUNNER", "")
    runner = Path(runner_text).expanduser()
    try:
        if not runner_text or not runner.is_absolute() or not runner.is_file() or not os.access(runner, os.X_OK):
            status = "resource_wait" if is_baseline else "invalid"
            write(output, result(status, "set EVOX_AGENTX_RUNNER to an absolute executable", artifacts))
            return 0
        try:
            runner.resolve().relative_to(candidate)
        except ValueError:
            pass
        else:
            raise ValueError("EVOX_AGENTX_RUNNER must be outside the candidate worktree")
        recipe = candidate / RECIPE
        try:
            recipe.resolve().relative_to(candidate)
        except ValueError as exc:
            raise ValueError(f"candidate recipe escapes the worktree: {RECIPE}") from exc
        if recipe.is_symlink() or not recipe.is_file():
            raise ValueError(f"candidate is missing a regular {RECIPE}")
        runner_sha256 = hashlib.sha256(runner.read_bytes()).hexdigest()
        if baseline and runner_sha256 != baseline["runner_sha256"]:
            raise ValueError("runner differs from baseline provenance")

        head = subprocess.run(
            ["git", "-C", str(candidate), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        digest = hashlib.sha256(head.encode())
        digest.update(subprocess.run(
            ["git", "-C", str(candidate), "diff", "--binary", "HEAD"],
            check=True, capture_output=True,
        ).stdout)
        untracked = subprocess.run(
            ["git", "-C", str(candidate), "ls-files", "--others", "--exclude-standard", "-z"],
            check=True, capture_output=True,
        ).stdout.split(b"\0")
        for raw in sorted(path for path in untracked if path):
            digest.update(raw)
            digest.update((candidate / os.fsdecode(raw)).read_bytes())
        source_sha256 = digest.hexdigest()

        phase_metrics: dict[str, dict[str, Any]] = {}
        prior_runtime: dict[str, Any] | None = None
        for phase, duration, timeout in PHASES:
            directory = root / phase
            if directory.exists():
                shutil.rmtree(directory)
            directory.mkdir(parents=True)
            command = [
                str(runner), "--candidate", str(candidate), "--phase", phase,
                "--duration", str(duration), "--recipe", RECIPE,
                "--concurrency", "64", "--output", str(directory),
            ]
            try:
                completed = subprocess.run(
                    command, cwd=candidate, text=True, capture_output=True,
                    timeout=timeout, check=False,
                )
            except subprocess.TimeoutExpired as exc:
                stdout = (
                    exc.stdout.decode(errors="replace")
                    if isinstance(exc.stdout, bytes) else exc.stdout or ""
                )
                stderr = (
                    exc.stderr.decode(errors="replace")
                    if isinstance(exc.stderr, bytes) else exc.stderr or ""
                )
                (directory / "runner.stdout.log").write_text(stdout)
                (directory / "runner.stderr.log").write_text(stderr)
                artifacts.extend(str(path) for path in sorted(directory.rglob("*")) if path.is_file())
                write(output, result("invalid", f"{phase} runner timed out", artifacts))
                return 0
            (directory / "runner.stdout.log").write_text(completed.stdout)
            (directory / "runner.stderr.log").write_text(completed.stderr)
            artifacts.extend(str(path) for path in sorted(directory.rglob("*")) if path.is_file())
            if completed.returncode:
                failure = directory / "failure.json"
                if failure.is_file():
                    failure_data = json.loads(failure.read_text())
                    if failure_data.get("status") == "resource_wait":
                        write(output, result("resource_wait", str(failure_data.get("summary", phase)), artifacts))
                        return 0
                write(output, result("invalid", f"{phase} runner exited {completed.returncode}", artifacts))
                return 0

            runtime = json.loads((directory / "runtime.json").read_text())
            expected = {
                "hardware": "MI355X", "gpu_count": 4, "model": MODEL,
                "dataset": DATASET, "agentx_version": "1.0.6", "recipe": RECIPE,
                "concurrency": 64, "duration_s": duration, "random_seed": 42,
                "source_sha256": source_sha256, "runner_sha256": runner_sha256,
            }
            if any(runtime.get(key) != value for key, value in expected.items()):
                raise ValueError(f"{phase} runtime provenance does not match the task contract")
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", str(runtime.get("image_digest", ""))):
                raise ValueError(f"{phase} runtime has no immutable image digest")
            if not all(isinstance(runtime.get(key), str) and runtime[key] for key in LOCKED_PROVENANCE):
                raise ValueError(f"{phase} runtime provenance is incomplete")
            for key in ("model_revision", "trace_revision"):
                if not re.fullmatch(r"[0-9a-f]{40,64}", runtime[key]):
                    raise ValueError(f"{phase} runtime has no immutable {key}")
            if baseline and any(runtime[key] != baseline[key] for key in LOCKED_PROVENANCE):
                raise ValueError(f"{phase} runtime differs from baseline provenance")
            if prior_runtime and any(runtime[key] != prior_runtime[key] for key in LOCKED_PROVENANCE):
                raise ValueError("short and full runtime provenance differ")
            prior_runtime = runtime

            exports = sorted(directory.rglob("profile_export_aiperf.json"))
            if len(exports) != 1:
                raise ValueError(f"{phase} produced {len(exports)} AgentX exports")
            export = json.loads(exports[0].read_text())
            if export.get("metadata", {}).get("submission_valid") is not True:
                raise ValueError(f"{phase} AgentX submission is not valid")
            if export.get("was_cancelled") is not False:
                raise ValueError(f"{phase} AgentX run was cancelled")
            if export.get("run_info", {}).get("random_seed") != 42:
                raise ValueError(f"{phase} AgentX seed is not 42")
            requests = metric(export, "request_count")
            errors = metric(export, "error_request_count")
            throughput = metric(export, "output_token_throughput")
            ttft_p99 = metric(export, "time_to_first_token", "p99")
            itl_p99 = metric(export, "inter_token_latency", "p99")
            if requests <= 0 or errors < 0 or errors / requests > 0.10 or throughput <= 0:
                raise ValueError(f"{phase} AgentX completion/error gate failed")
            phase_metrics[phase] = {
                "output_token_throughput": throughput,
                "request_count": requests,
                "error_request_count": errors,
                "ttft_p99_ms": ttft_p99,
                "itl_p99_ms": itl_p99,
            }

        full = phase_metrics["full"]
        metrics = {
            "short": phase_metrics["short"], "full": full,
            "image_digest": prior_runtime["image_digest"],
            "model_revision": prior_runtime["model_revision"],
            "trace_revision": prior_runtime["trace_revision"],
            "runner_sha256": prior_runtime["runner_sha256"],
        }
        write(output, result(
            "ok", f"full AgentX output throughput={full['output_token_throughput']:.4f} tok/s",
            artifacts, eligible=True, score=full["output_token_throughput"], metrics=metrics,
            checks=[{"name": "short_agentx", "passed": True},
                    {"name": "full_agentx", "passed": True}],
        ))
    except (OSError, ValueError, KeyError, json.JSONDecodeError, subprocess.CalledProcessError) as exc:
        artifacts = sorted(set(artifacts + [
            str(path) for path in root.rglob("*") if path.is_file()
        ]))
        write(output, result("invalid", f"judge failure: {type(exc).__name__}: {exc}", artifacts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
