from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

os.environ.setdefault("FLUX_MXFP4_FLYDSL_QUANT", "1")
os.environ.setdefault("PRIMUS_TURBO_GEMM_BACKEND", "FP4:FLYDSL")
os.environ.setdefault("PRIMUS_TURBO_AUTO_TUNE", "1")

import torch
from omniflow.models.flux.mxfp4 import MXFP4Linear

SHAPES = [
    ("double_qkv", 8192, 9216, 3072),
    ("double_proj", 8192, 3072, 3072),
    ("double_mlp_up", 8192, 12288, 3072),
    ("double_mlp_down", 8192, 3072, 12288),
    ("single_linear1", 16384, 21504, 3072),
    ("single_linear2", 16384, 3072, 15360),
]


def quality(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    actual_f, expected_f = actual.detach().float(), expected.detach().float()
    cosine = torch.nn.functional.cosine_similarity(
        actual_f.reshape(1, -1), expected_f.reshape(1, -1)
    ).item()
    relative_l2 = (actual_f - expected_f).norm().div(expected_f.norm()).item()
    return {"cosine": cosine, "relative_l2": relative_l2}


def bench(fn, warmup: int = 20, repeats: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def run_shape(name: str, m: int, n: int, k: int) -> dict:
    torch.manual_seed(1701 + m + 3 * n + 7 * k)
    base = torch.nn.Linear(k, n, bias=False, device="cuda", dtype=torch.bfloat16)
    layer = MXFP4Linear(base, "mxfp4", preshuffle=False)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn((m, n), device="cuda", dtype=torch.bfloat16)
    inputs = [tensor.detach().clone() for tensor in (x, layer.weight, grad)]

    def step():
        output = layer(x)
        dx, dw = torch.autograd.grad(output, (x, layer.weight), grad)
        return output, dx, dw

    latency = bench(step)
    output, dx, dw = step()
    with torch.no_grad():
        references = (
            torch.nn.functional.linear(x, layer.weight),
            grad @ layer.weight,
            grad.T @ x,
        )
    torch.cuda.synchronize()
    quality_metrics = [
        quality(actual, expected)
        for actual, expected in zip((output, dx, dw), references)
    ]
    passed = (
        output.shape == (m, n)
        and dx.shape == (m, k)
        and dw.shape == (n, k)
        and all(torch.isfinite(tensor).all().item() for tensor in (output, dx, dw))
        and all(
            torch.equal(current.detach(), original)
            for current, original in zip((x, layer.weight, grad), inputs)
        )
        and all(metric["cosine"] >= 0.98 for metric in quality_metrics)
        and all(metric["relative_l2"] <= 0.25 for metric in quality_metrics)
    )
    return {
        "name": name,
        "shape": [m, n, k],
        "latency_ms": latency,
        "passed": passed,
        "quality": quality_metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or "gfx950" not in getattr(
        torch.cuda.get_device_properties(0), "gcnArchName", "gfx950"
    ):
        raise RuntimeError("gfx950 GPU required")

    rows = []
    for shape in SHAPES:
        rows.append(run_shape(*shape))
        torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"rows": rows}, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
