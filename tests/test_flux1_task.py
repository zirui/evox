import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

TASK_DIR = Path(__file__).parents[1] / "tasks" / "flux1"


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, TASK_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


profile_adapter = load_module("profile_adapter", "profile_adapter.py")
judge = load_module("flux1_judge", "judge.py")


def write_log(path, throughput=80.0, loss_shift=0.0):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    seconds_per_step = judge.SAMPLES_PER_GPU_STEP / throughput
    lines = []
    for step in range(10, judge.WINDOW_END + 1, 10):
        stamp = start + timedelta(seconds=step * seconds_per_step)
        loss = 1.0 - step / 1000 + loss_shift
        lines.append(
            f"{stamp.isoformat(sep=' ', timespec='milliseconds')} | INFO | "
            f"step={step} loss={loss} step_time={seconds_per_step:.6f}s "
            f"throughput={throughput}samples/gpu/s"
        )
    path.write_text("\n".join(lines) + "\n")


def test_exact_wall_rate_and_short_gate(tmp_path):
    reference_log = tmp_path / "reference.log"
    candidate_log = tmp_path / "candidate.log"
    write_log(reference_log, 80.0)
    write_log(candidate_log, 100.0, 0.005)
    reference = judge.parse_logs([reference_log])
    candidate = judge.parse_logs([candidate_log])
    checks, metrics = judge.check_candidate(reference, candidate)
    assert all(check["passed"] for check in checks)
    assert metrics["one_node_samples_per_gpu_s"] == pytest.approx(100.0, rel=1e-4)
    assert metrics["one_node_wall_window"]["samples_per_gpu"] == 25_600
    assert metrics["one_node_wall_window"]["logged_window_median"] == 100.0
    assert metrics["projected_4n_ttq_s_at_8704_at_93pct"] == pytest.approx(
        8704 * 1024 / (100 * 32 * 0.93)
    )


def test_wall_rate_requires_timestamp_and_fixed_steps(tmp_path):
    path = tmp_path / "run.log"
    path.write_text("step=40 loss=1 step_time=1s throughput=128samples/gpu/s\n")
    with pytest.raises(ValueError, match="timestamp"):
        judge.parse_logs([path])
    write_log(path)
    parsed = judge.parse_logs([path])
    parsed["train"] = [row for row in parsed["train"] if row["step"] != 100]
    with pytest.raises(ValueError, match="missing fixed-window"):
        judge.wall_rate(parsed)


def test_runtime_and_topology_evidence(tmp_path):
    (tmp_path / "launch_manifest.json").write_text(
        json.dumps(
            {
                "nodes": 1,
                "gpus_per_node": 8,
                "local_batch_size": 32,
                "gradient_accumulation_steps": 4,
                "global_batch_size": 1024,
            }
        )
    )
    (tmp_path / "runtime.json").write_text(
        json.dumps(
            {
                "docker_image": "example/image:v1",
                "docker_image_id": "sha256:" + "a" * 64,
                "node": "node0",
                "config": judge.RECIPES["pareto_b"],
                "cache_seed": "/cache/exact.tar.zst",
            }
        )
    )
    (tmp_path / "launcher.log").write_text(
        f"[flux1] config={judge.RECIPES['pareto_b']} nnodes=1 mbs=32 ga=4 gbs=1024\n"
        "[flux1-runtime] image=example/image:v1 cache=/cache/exact.tar.zst\n"
    )
    judge.validate_evidence(tmp_path, judge.RECIPES["pareto_b"])
    runtime = json.loads((tmp_path / "runtime.json").read_text())
    runtime["docker_image_id"] = "mutable"
    (tmp_path / "runtime.json").write_text(json.dumps(runtime))
    with pytest.raises(ValueError, match="sha256"):
        judge.validate_evidence(tmp_path, judge.RECIPES["pareto_b"])

    runtime["docker_image_id"] = "sha256:" + "a" * 64
    (tmp_path / "runtime.json").write_text(json.dumps(runtime))
    (tmp_path / "launcher.log").write_text(
        f"[flux1] config={judge.RECIPES['pareto_b']} nnodes=1 mbs=16 ga=4 gbs=512\n"
        "[flux1-runtime] image=example/image:v1 cache=/cache/exact.tar.zst\n"
    )
    with pytest.raises(ValueError, match="actual launcher topology"):
        judge.validate_evidence(tmp_path, judge.RECIPES["pareto_b"])


def test_source_digest_covers_untracked_files(tmp_path):
    import subprocess

    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.email", "test@example.com"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.name", "Test"], check=True
    )
    (tmp_path / "tracked").write_text("a")
    subprocess.run(["git", "-C", str(tmp_path), "add", "tracked"], check=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "commit", "-m", "base"],
        check=True,
        capture_output=True,
    )
    _, before = judge.source_digest(tmp_path)
    (tmp_path / "untracked").write_text("b")
    _, after = judge.source_digest(tmp_path)
    assert before != after


def test_profile_adapter_keeps_evidence_bounded(tmp_path):
    trace = tmp_path / "rank0.pt.trace.json"
    trace.write_text(
        json.dumps(
            {
                "traceEvents": [
                    {
                        "name": "hipLaunchKernel",
                        "cat": "hip_runtime",
                        "ph": "X",
                        "ts": 0,
                        "dur": 2,
                        "args": {"correlation": 7, "Call stack": "train.py:42"},
                    },
                    {
                        "name": "kernel_gemm_4w",
                        "cat": "Kernel",
                        "ph": "X",
                        "ts": 10,
                        "dur": 100,
                        "args": {"device": 0, "stream": 1, "correlation": 7, "rank": 0},
                    },
                    {
                        "name": "rcclAllReduce",
                        "cat": "Kernel",
                        "ph": "X",
                        "ts": 50,
                        "dur": 80,
                        "args": {"device": 0, "stream": 2, "rank": 0},
                    },
                ]
            }
        )
    )
    result = profile_adapter.adapt_trace(trace)
    assert result["status"] == "ok"
    assert result["overlap"][0]["overlap_ns"] == 60_000
    assert result["code_anchors"] == [
        {"source": "train.py:42", "gpu_time_upper_bound_ns": 100_000}
    ]
