from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

FILES = [
    "primus_turbo/flydsl/gemm/gemm_mxfp4_kernel.py",
    "primus_turbo/flydsl/quantization/mxfp4_quant_kernel.py",
]
OMNIFLOW = Path(
    os.environ.get("FLUX1_MXFP4_OMNIFLOW", "/shared_nfs/zirui/code/OmniFlow-evox-flux1")
)
OMNIFLOW_COMMIT = os.environ.get(
    "FLUX1_MXFP4_OMNIFLOW_COMMIT", "d94824d37f30bfd9fb7df8ba795511f7a1cf856e"
)
DATA = Path(os.environ.get("FLUX1_MXFP4_DATA", "/shared_nfs/zirui/data"))
BASE_IMAGE = os.environ.get(
    "FLUX1_MXFP4_BASE_IMAGE", "zirui3/primus-v26.3-flux-mxfp4:v0.3"
)
BASE_IMAGE_ID = os.environ.get(
    "FLUX1_MXFP4_BASE_IMAGE_ID",
    "sha256:6088c41bc3bf68ef4d43d49a783944e6950a172ece18953d067580f587aa9f9f",
)
CACHE_SEED = os.environ.get(
    "FLUX1_MXFP4_CACHE_SEED",
    "/shared_nfs/zirui/runs/mxfp4-pr-adoption-crs/raw-v03c-pareto-b/cache-1n-exact.tar.zst",
)
NODE = os.environ.get("FLUX1_MXFP4_NODE", "crsuse2-m2m-030")


def run(
    command: list[str], *, capture: bool = False, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess:
    completed = subprocess.run(
        command,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
        env=env,
        check=False,
    )
    if capture and completed.stdout:
        print(completed.stdout, end="")
    return completed


def remote(command: str, *, capture: bool = False) -> subprocess.CompletedProcess:
    return run(["ssh", "-o", "BatchMode=yes", NODE, command], capture=capture)


def verify_environment() -> None:
    commit = run(
        ["git", "-C", str(OMNIFLOW), "rev-parse", OMNIFLOW_COMMIT], capture=True
    ).stdout.strip()
    if commit != OMNIFLOW_COMMIT:
        raise RuntimeError(f"OmniFlow commit unavailable: {OMNIFLOW_COMMIT}")
    if not Path(CACHE_SEED).is_file():
        raise RuntimeError(f"cache seed unavailable: {CACHE_SEED}")
    inspected = remote(
        f"docker image inspect -f '{{{{.Id}}}}' {shlex.quote(BASE_IMAGE)}", capture=True
    )
    image_id = inspected.stdout.strip().splitlines()[-1] if inspected.stdout else ""
    if inspected.returncode or image_id != BASE_IMAGE_ID:
        raise RuntimeError(
            f"base image mismatch: expected {BASE_IMAGE_ID}, "
            f"got {image_id or 'missing'}"
        )


def prepare_omniflow(output: Path) -> Path:
    tree = output / "omniflow"
    archive = output / "omniflow.tar"
    with archive.open("wb") as handle:
        subprocess.run(
            ["git", "-C", str(OMNIFLOW), "archive", "--format=tar", OMNIFLOW_COMMIT],
            stdout=handle,
            stderr=subprocess.PIPE,
            check=True,
        )
    tree.mkdir()
    with tarfile.open(archive) as handle:
        handle.extractall(tree, filter="data")
    archive.unlink()
    config = tree / "examples/mlperf/flux1/config_1n_gbs1024_mxfp4_pareto_b_flydsl.sh"
    if not config.is_file():
        raise RuntimeError(f"OmniFlow commit lacks {config.name}")
    return tree


def image_identity(tree: Path) -> str:
    digest = hashlib.sha256(BASE_IMAGE_ID.encode())
    digest.update(OMNIFLOW_COMMIT.encode())
    for relative in FILES:
        digest.update(relative.encode())
        digest.update((tree / relative).read_bytes())
    return digest.hexdigest()


def image_for(tree: Path, output: Path) -> tuple[str, str, str]:
    source_digest = image_identity(tree)
    tag = f"local/evox-flux1-mxfp4:{source_digest[:16]}"
    labels = {
        "evox.base_image_id": BASE_IMAGE_ID,
        "evox.omniflow_commit": OMNIFLOW_COMMIT,
        "evox.source_digest": source_digest,
    }
    inspected = remote(
        f"docker image inspect -f '{{{{json .Config.Labels}}}}' {shlex.quote(tag)}",
        capture=True,
    )
    actual_labels = None
    if inspected.returncode == 0 and inspected.stdout.strip():
        actual_labels = json.loads(inspected.stdout.strip().splitlines()[-1])
    if not isinstance(actual_labels, dict) or any(
        actual_labels.get(key) != value for key, value in labels.items()
    ):
        dockerfile = output / f"Dockerfile.{source_digest[:16]}"
        lines = [f"FROM {BASE_IMAGE}"]
        lines.extend(f'LABEL {key}="{value}"' for key, value in labels.items())
        for relative in FILES:
            destination = f"/opt/venv/lib/python3.12/site-packages/{relative}"
            lines.append(f"COPY {relative} {destination}")
        dockerfile.write_text("\n".join(lines) + "\n")
        command = shlex.join(
            [
                "docker",
                "build",
                "--network=host",
                "-t",
                tag,
                "-f",
                str(dockerfile),
                str(tree),
            ]
        )
        completed = remote(command, capture=True)
        if completed.returncode:
            raise RuntimeError(f"image build failed on {NODE}")
    inspected = remote(
        f"docker image inspect -f '{{{{.Id}}}}' {shlex.quote(tag)}", capture=True
    )
    if inspected.returncode or not inspected.stdout.strip():
        raise RuntimeError(f"cannot resolve child image ID: {tag}")
    return tag, inspected.stdout.strip().splitlines()[-1], source_digest


def kernel_run(
    image: str, label: str, output: Path, bench: Path, omniflow: Path
) -> dict:
    result = output / f"{label}.json"
    command = [
        "docker",
        "run",
        "--rm",
        "--device=/dev/kfd",
        "--device=/dev/dri",
        "--group-add",
        "video",
        "--ipc=host",
        "--shm-size=32g",
        "-e",
        "HIP_VISIBLE_DEVICES=0",
        "-e",
        "PYTHONPATH=/workspace/OmniFlow/src",
        "-v",
        f"{omniflow}:/workspace/OmniFlow:ro",
        "-v",
        f"{bench.parent}:/task:ro",
        "-v",
        f"{output}:/out",
        "-w",
        "/workspace/OmniFlow",
        image,
        "python3",
        f"/task/{bench.name}",
        "--output",
        f"/out/{result.name}",
    ]
    completed = remote(shlex.join(command), capture=True)
    if completed.returncode or not result.is_file():
        raise RuntimeError(f"{label} kernel benchmark failed")
    return json.loads(result.read_text())


def quality_not_regressed(baseline: dict, candidate: dict) -> bool:
    return all(
        candidate_metric["cosine"] >= baseline_metric["cosine"] - 1e-4
        and candidate_metric["relative_l2"]
        <= max(
            baseline_metric["relative_l2"] * 1.02,
            baseline_metric["relative_l2"] + 1e-4,
        )
        for baseline_metric, candidate_metric in zip(
            baseline["quality"], candidate["quality"]
        )
    )


def kernel_phase(candidate: Path, baseline: Path, output: Path, bench: Path) -> None:
    omniflow = prepare_omniflow(output)
    base_image, base_image_id, base_digest = image_for(baseline, output)
    cand_image, cand_image_id, cand_digest = image_for(candidate, output)
    (output / "kernel_runtime.json").write_text(
        json.dumps(
            {
                "primus_base_commit": os.environ["FLUX1_MXFP4_BASE_COMMIT"],
                "omniflow_commit": OMNIFLOW_COMMIT,
                "base_image": BASE_IMAGE,
                "base_image_id": BASE_IMAGE_ID,
                "baseline_child_image": base_image,
                "baseline_child_image_id": base_image_id,
                "baseline_source_digest": base_digest,
                "candidate_child_image": cand_image,
                "candidate_child_image_id": cand_image_id,
                "candidate_source_digest": cand_digest,
                "node": NODE,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    if base_image == cand_image:
        measured = kernel_run(base_image, "baseline", output, bench, omniflow)
        runs = [measured, measured, measured, measured]
    else:
        runs = [
            kernel_run(base_image, "baseline_a", output, bench, omniflow),
            kernel_run(cand_image, "candidate_a", output, bench, omniflow),
            kernel_run(cand_image, "candidate_b", output, bench, omniflow),
            kernel_run(base_image, "baseline_b", output, bench, omniflow),
        ]
    indexed = [{tuple(row["shape"]): row for row in result["rows"]} for result in runs]
    rows = []
    baseline_weighted = candidate_weighted = 0.0
    for shape in sorted(indexed[0]):
        base_a, cand_a, cand_b, base_b = (result.get(shape) for result in indexed)
        baseline_ms = math.sqrt(base_a["latency_ms"] * base_b["latency_ms"])
        speedup = math.sqrt(
            (base_a["latency_ms"] / cand_a["latency_ms"])
            * (base_b["latency_ms"] / cand_b["latency_ms"])
        )
        candidate_ms = baseline_ms / speedup
        compared = (base_a, cand_a, cand_b, base_b)
        passed = bool(all(row and row.get("passed") for row in compared))
        if passed:
            passed = quality_not_regressed(base_a, cand_a)
            passed &= quality_not_regressed(base_b, cand_b)
        rows.append(
            {
                "shape": list(shape),
                "passed": passed,
                "baseline_ms": baseline_ms,
                "candidate_ms": candidate_ms,
            }
        )
        if passed:
            baseline_weighted += 38 * baseline_ms
            candidate_weighted += 38 * candidate_ms
    payload = {
        "correct": len(rows) == 6 and all(row["passed"] for row in rows),
        "baseline_weighted_ms": baseline_weighted,
        "candidate_weighted_ms": candidate_weighted,
        "shapes": rows,
    }
    (output / "kernel_metrics.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )


def write_manifest(output: Path, nodes: int, ga: int) -> None:
    manifest = {
        "nodes": nodes,
        "gpus_per_node": 8,
        "local_batch_size": 32,
        "gradient_accumulation_steps": ga,
        "global_batch_size": 1024,
    }
    (output / "launch_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


def short_phase(tree: Path, output: Path, profile: bool = False) -> None:
    omniflow = prepare_omniflow(output)
    image, image_id, source_digest = image_for(tree, output)
    name = f"evox-flux1-mxfp4-{output.name}"
    values = {
        "DATA_ROOT": str(DATA),
        "OUTPUT_ROOT": str(output),
        "OUTPUT_DIR": "/output/output",
        "DOCKER_IMAGE": image,
        "FLUX_CONFIG": "config_1n_gbs1024_mxfp4_pareto_b_flydsl.sh",
        "CONTAINER_NAME": name,
        "MAX_STEPS": "40" if profile else "256",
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
        "TORCHINDUCTOR_CACHE_SEED": CACHE_SEED,
    }
    command = (
        "cd "
        + shlex.quote(str(omniflow))
        + " && env "
        + " ".join(f"{key}={shlex.quote(value)}" for key, value in values.items())
        + " bash examples/mlperf/flux1/run_with_docker.sh"
    )
    completed = remote(command, capture=True)
    if completed.returncode:
        raise RuntimeError("one-node workload failed")
    write_manifest(output, 1, 4)
    (output / "runtime.json").write_text(
        json.dumps(
            {
                "primus_base_commit": os.environ["FLUX1_MXFP4_BASE_COMMIT"],
                "omniflow_commit": OMNIFLOW_COMMIT,
                "base_image": BASE_IMAGE,
                "base_image_id": BASE_IMAGE_ID,
                "docker_image": image,
                "docker_image_id": image_id,
                "primus_source_digest": source_digest,
                "node": NODE,
                "config": values["FLUX_CONFIG"],
                "cache_seed": CACHE_SEED,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel-bench", type=Path, required=True)
    args = parser.parse_args()
    phase = os.environ["FLUX1_MXFP4_PHASE"]
    candidate = Path(os.environ["FLUX1_MXFP4_CANDIDATE"]).resolve()
    baseline = Path(os.environ["FLUX1_MXFP4_BASELINE"]).resolve()
    output = Path(os.environ["OUTPUT_ROOT"]).resolve()
    kernel_bench = args.kernel_bench.resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        verify_environment()
        if phase == "kernel":
            kernel_phase(candidate, baseline, output, kernel_bench)
        elif phase == "short_reference":
            short_phase(baseline, output)
        elif phase == "short_candidate":
            short_phase(candidate, output)
        elif phase == "profile":
            short_phase(candidate, output, profile=True)
        else:
            raise ValueError(f"unknown phase: {phase}")
    except (OSError, RuntimeError, KeyError, json.JSONDecodeError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
