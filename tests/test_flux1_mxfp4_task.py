import importlib.util
import json
import sys
from pathlib import Path

import pytest

TASK_DIR = Path(__file__).parents[1] / "tasks" / "flux1-mxfp4"


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, TASK_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


profile_adapter = load_module("flux1_mxfp4_profile_adapter", "profile_adapter.py")
judge = load_module("flux1_mxfp4_judge", "judge.py")
runner = load_module("flux1_mxfp4_runner", "runner.py")


def short_run(loss_shift=0.0, throughput=90.0):
    seconds_per_step = judge.SAMPLES_PER_GPU_STEP / throughput
    return {
        "train": [
            {
                "step": step,
                "loss": 1.0 - step / 1000 + loss_shift,
                "step_time_s": seconds_per_step,
                "samples_per_gpu_s": throughput,
                "timestamp": step * seconds_per_step,
            }
            for step in range(10, 241, 10)
        ]
    }


def test_kernel_metrics_and_short_gate(tmp_path):
    path = tmp_path / "kernel_metrics.json"
    path.write_text(
        json.dumps(
            {
                "correct": True,
                "baseline_weighted_ms": 10.0,
                "candidate_weighted_ms": 9.0,
                "shapes": [
                    {"shape": list(shape), "passed": True}
                    for shape in sorted(judge.KERNEL_SHAPES)
                ],
            }
        )
    )
    checks, metrics = judge.load_kernel_metrics(path)
    assert all(check["passed"] for check in checks)
    assert metrics["kernel_weighted_speedup"] == pytest.approx(10 / 9)

    checks, metrics = judge.check_short(short_run(), short_run(0.005, 100.0))
    assert all(check["passed"] for check in checks)
    assert metrics["one_node_samples_per_gpu_s"] == pytest.approx(100.0)
    assert metrics["one_node_wall_window"]["samples_per_gpu"] == 25_600


def test_runtime_and_kernel_provenance(tmp_path):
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
    runtime = {
        "primus_base_commit": judge.BASE,
        "omniflow_commit": "a" * 40,
        "base_image": "base:v1",
        "base_image_id": "sha256:" + "b" * 64,
        "docker_image": "candidate:v1",
        "docker_image_id": "sha256:" + "c" * 64,
        "primus_source_digest": "d" * 64,
        "node": "node0",
        "config": "config_1n_gbs1024_mxfp4_pareto_b_flydsl.sh",
        "cache_seed": "/cache/exact.tar.zst",
    }
    (tmp_path / "runtime.json").write_text(json.dumps(runtime))
    (tmp_path / "launcher.log").write_text(
        "[flux1] config=config_1n_gbs1024_mxfp4_pareto_b_flydsl.sh "
        "nnodes=1 mbs=32 ga=4 gbs=1024\n"
        "[flux1-runtime] image=candidate:v1 cache=/cache/exact.tar.zst\n"
    )
    assert judge.validate_runtime(tmp_path) == runtime

    kernel_runtime = {
        "primus_base_commit": judge.BASE,
        "omniflow_commit": "a" * 40,
        "base_image": "base:v1",
        "base_image_id": "sha256:" + "b" * 64,
        "baseline_child_image": "baseline:v1",
        "baseline_child_image_id": "sha256:" + "c" * 64,
        "baseline_source_digest": "d" * 64,
        "candidate_child_image": "candidate:v1",
        "candidate_child_image_id": "sha256:" + "e" * 64,
        "candidate_source_digest": "f" * 64,
        "node": "node0",
    }
    (tmp_path / "kernel_runtime.json").write_text(json.dumps(kernel_runtime))
    judge.validate_kernel_runtime(tmp_path)


def test_child_image_identity_includes_source_and_base_image(tmp_path, monkeypatch):
    for relative in runner.FILES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative)
    first = runner.image_identity(tmp_path)
    (tmp_path / runner.FILES[0]).write_text("changed")
    assert runner.image_identity(tmp_path) != first
    monkeypatch.setattr(runner, "BASE_IMAGE_ID", "sha256:" + "f" * 64)
    assert runner.image_identity(tmp_path) != first


def test_kernel_quality_is_tolerant_but_bounded():
    baseline = {
        "quality": [
            {"cosine": 0.995, "relative_l2": 0.10},
            {"cosine": 0.990, "relative_l2": 0.20},
        ]
    }
    candidate = {
        "quality": [
            {"cosine": 0.99495, "relative_l2": 0.101},
            {"cosine": 0.98995, "relative_l2": 0.202},
        ]
    }
    assert runner.quality_not_regressed(baseline, candidate)
    candidate["quality"][0]["cosine"] = 0.98
    assert not runner.quality_not_regressed(baseline, candidate)


def test_profile_adapter_labels_mxfp4_kernels(tmp_path):
    trace = tmp_path / "rank0.pt.trace.json"
    trace.write_text(
        json.dumps(
            {
                "traceEvents": [
                    {
                        "name": "kernel_gemm_4w_1",
                        "cat": "Kernel",
                        "ph": "X",
                        "ts": 1,
                        "dur": 5,
                        "args": {"rank": 0, "device": 0, "stream": 1},
                    },
                    {
                        "name": "flydsl_quant_mxfp4_dual",
                        "cat": "Kernel",
                        "ph": "X",
                        "ts": 7,
                        "dur": 2,
                        "args": {"rank": 0, "device": 0, "stream": 1},
                    },
                    {
                        "name": "hipblas_gemm_test",
                        "cat": "Kernel",
                        "ph": "X",
                        "ts": 10,
                        "dur": 4,
                        "args": {"rank": 0, "device": 0, "stream": 1},
                    },
                ]
            }
        )
    )
    result = profile_adapter.adapt_trace(trace)
    assert {row["category"] for row in result["kernels"]} == {
        "mxfp4_gemm",
        "quant_pack",
        "gemm",
    }
