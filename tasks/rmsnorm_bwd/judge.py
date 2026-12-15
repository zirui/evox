from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

COUNTERS = [
    "SQ_WAVES",
    "SQ_INSTS_VALU",
    "SQ_INSTS_SALU",
    "SQ_INSTS_MFMA",
    "SQ_INSTS_VMEM_RD",
    "SQ_INSTS_VMEM_WR",
    "SQ_INSTS_LDS",
    "TCC_HIT",
    "TCC_MISS",
]


def find_root(env: str, candidates: list[str], marker: str) -> Path:
    for raw in [os.environ.get(env), *candidates]:
        if raw and (Path(raw).expanduser() / marker).exists():
            return Path(raw).expanduser().resolve()
    raise FileNotFoundError(f"{env} not found")


def write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    artifacts = output.parent / "rmsnorm_bwd"
    artifacts.mkdir(parents=True, exist_ok=True)
    candidate = Path(args.candidate) / "tasks" / "rmsnorm_bwd" / "candidate.py"

    try:
        if not shutil.which("rocprofv3"):
            raise RuntimeError("rocprofv3 not found")
        kernel_evals = find_root(
            "KERNEL_EVALS_ROOT",
            ["/shared_nfs/zirui/code/kernel-evals", "/zirui/code/kernel-evals"],
            "kernel_evals/evaluator.py",
        )
        auto_kernel = find_root(
            "AUTO_KERNEL_ROOT",
            ["/shared_nfs/zirui/code/auto-kernel", "/zirui/code/auto-kernel"],
            "autokernel/tools/validate_kernel_evals.py",
        )
        rocprof_skill = find_root(
            "ROCPROF_SKILL_ROOT",
            ["/shared_nfs/zirui/code/rocprof-skill", "/zirui/code/rocprof-skill"],
            "helpers/profile_runner.py",
        )
    except (FileNotFoundError, RuntimeError) as exc:
        write(output, {"status": "resource_wait", "eligible": False, "score": None,
                       "metrics": {}, "checks": [], "artifacts": [],
                       "profile": {"status": "resource_wait", "summary": str(exc)},
                       "summary": str(exc)})
        return 0

    env = os.environ.copy()
    env["KERNEL_EVALS_ROOT"] = str(kernel_evals)
    env["ROCPROF_SKILL_ROOT"] = str(rocprof_skill)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(auto_kernel), str(kernel_evals), env.get("PYTHONPATH", "")]
    )
    validation_path = artifacts / "validation.json"
    validation_cmd = [
        sys.executable, "-m", "autokernel.tools.validate_kernel_evals",
        "--task", "rmsnorm_bwd", "--candidate", str(candidate),
        "--candidate-symbol", "run", "--candidate-id", candidate.stem,
        "--objective-device", "cuda", "--comparison-baseline", "torch",
        "--benchmark-integrity", "fresh_inputs_per_trial", "--out", str(validation_path),
    ]
    try:
        validation = subprocess.run(
            validation_cmd, cwd=auto_kernel, env=env, text=True, capture_output=True,
            timeout=600, check=False,
        )
    except subprocess.TimeoutExpired:
        write(output, {"status": "error", "eligible": False, "score": None,
                       "metrics": {}, "checks": [], "artifacts": [],
                       "profile": {"status": "skipped", "summary": "validation timed out"},
                       "summary": "kernel-evals validation timed out"})
        return 0
    (artifacts / "validation.stdout.log").write_text(validation.stdout)
    (artifacts / "validation.stderr.log").write_text(validation.stderr)
    if not validation_path.exists():
        write(output, {"status": "error", "eligible": False, "score": None,
                       "metrics": {}, "checks": [], "artifacts": [],
                       "profile": {"status": "skipped", "summary": "validation failed"},
                       "summary": f"validation exited {validation.returncode}"})
        return 0
    validation_result = json.loads(validation_path.read_text())
    reason = str(validation_result.get("reason", ""))
    unavailable = validation_result.get("status") == "RESOURCE_WAIT" or any(
        marker in reason.lower()
        for marker in ("no module named", "not found", "unavailable", "no cuda", "no gpu")
    )
    if unavailable:
        write(output, {"status": "resource_wait", "eligible": False, "score": None,
                       "metrics": {}, "checks": [], "artifacts": [str(validation_path)],
                       "profile": {"status": "resource_wait", "summary": reason},
                       "summary": reason or "validation resource wait"})
        return 0
    if validation_result.get("status") != "ok" or not validation_result.get("correct"):
        write(output, {"status": "invalid", "eligible": False, "score": None,
                       "metrics": validation_result.get("run_level_metrics", {}),
                       "checks": [{"name": "kernel_evals", "passed": False}],
                       "artifacts": [str(validation_path)],
                       "profile": {"status": "skipped", "summary": "correctness failed"},
                       "summary": validation_result.get("reason", "kernel-evals failed")})
        return 0

    sys.path.insert(0, str(rocprof_skill / "helpers"))
    from profile_runner import run_rocprof_profile

    payload = artifacts / "profile_payload.json"
    counter_payload = artifacts / "profile_counter_payload.json"
    profile_command = [
        sys.executable, str(Path(__file__).with_name("profile.py")),
        "--candidate", str(candidate), "--out", str(payload),
    ]
    profile_dir = artifacts / "profile"
    (profile_dir / "reports" / "trace").mkdir(parents=True, exist_ok=True)
    (profile_dir / "reports" / "counters").mkdir(parents=True, exist_ok=True)
    try:
        profile = run_rocprof_profile(
            command=profile_command,
            counter_command=[*profile_command[:-1], str(counter_payload)],
            run_dir=profile_dir,
            tag="rmsnorm_bwd",
            metadata={"task": "rmsnorm_bwd", "candidate": candidate.stem, "target": "gfx950"},
            cwd=profile_dir,
            env=env,
            counters=COUNTERS,
            timeout_s=300,
            payload_path=payload,
            counter_payload_path=counter_payload,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        profile = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
    write(artifacts / "profile.json", profile)
    if profile.get("status") != "ok" or profile.get("analysis_status") != "ok":
        status = "resource_wait" if profile.get("status") == "resource_wait" else "error"
        write(output, {"status": status, "eligible": False, "score": None,
                       "metrics": validation_result.get("run_level_metrics", {}),
                       "checks": [{"name": "kernel_evals", "passed": True}],
                       "artifacts": [str(validation_path), str(artifacts / "profile.json")],
                       "profile": {"status": status, "metrics": profile.get("metrics", {}),
                                   "summary": profile.get("reason", "rocprof analysis unavailable")},
                       "summary": "correct result, but required ROCm profile is unavailable"})
        return 0

    score = validation_result.get("objective_geomean_speedup") or validation_result.get("speedup")
    metrics = dict(validation_result.get("run_level_metrics", {}))
    metrics["speedup"] = score
    write(output, {"status": "ok", "eligible": True, "score": float(score),
                   "metrics": metrics,
                   "checks": [{"name": "kernel_evals", "passed": True},
                              {"name": "rocprof", "passed": True}],
                   "artifacts": [str(validation_path), str(artifacts / "profile.json")],
                   "profile": {"status": "ok", "metrics": profile.get("metrics", {}),
                               "artifacts": [profile.get("analysis_summary"),
                                             profile.get("kernel_summary"),
                                             profile.get("counter_summary"),
                                             profile.get("timeline_summary")],
                               "summary": "rocprof trace and counters parsed"},
                   "summary": f"kernel-evals passed; speedup={float(score):.4f}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
