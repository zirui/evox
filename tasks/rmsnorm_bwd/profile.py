"""Small rocprof workload for the RMSNorm backward objective case."""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location("evox_rmsnorm_candidate", args.candidate)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load candidate: {args.candidate}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    torch.manual_seed(1234)
    rows, hidden = 64, 1024
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(hidden, device="cuda", dtype=torch.bfloat16)
    grad = torch.randn_like(x)
    rsigma = torch.rsqrt(x.float().pow(2).mean(dim=-1) + 1.0e-5)
    with torch.no_grad():
        for _ in range(args.warmup):
            module.run(x, weight, grad, rsigma)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.iters):
            module.run(x, weight, grad, rsigma)
        torch.cuda.synchronize()
    payload = {
        "status": "ok",
        "case": "rocm_smoke",
        "shape": [rows, hidden],
        "dtype": "bfloat16",
        "iters": args.iters,
        "latency_us": (time.perf_counter() - start) * 1_000_000 / args.iters,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
