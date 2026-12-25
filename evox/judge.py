from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from .task import Task, expand_argv

STATUSES = {"ok", "invalid", "resource_wait", "error"}


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def changed_paths(worktree: Path) -> list[str]:
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
        cwd=worktree, capture_output=True, check=True,
    ).stdout.decode(errors="replace").split("\0")
    untracked = [path for path in untracked if path]
    if untracked:
        subprocess.run(["git", "add", "-N", "--", *untracked], cwd=worktree, check=True)
    result = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "-z", "HEAD", "--"],
        cwd=worktree, capture_output=True, check=True,
    )
    return sorted(path for path in result.stdout.decode(errors="replace").split("\0") if path)


def path_allowed(path: str, patterns: tuple[str, ...]) -> bool:
    for pattern in patterns:
        if fnmatch(path, pattern):
            return True
        if pattern.endswith("/**") and (path == pattern[:-3] or path.startswith(pattern[:-3] + "/")):
            return True
    return False


def validate_result(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise TypeError("judge result must be a JSON object")
    scope = raw.get("memory_scope")
    if scope is not None and (not isinstance(scope, str) or not scope.strip()):
        raise ValueError("memory_scope must be a non-empty string or null")
    status = raw.get("status")
    if status not in STATUSES:
        raise ValueError(f"unknown judge status: {status!r}")
    eligible = raw.get("eligible", False)
    if not isinstance(eligible, bool):
        raise TypeError("eligible must be boolean")
    score = raw.get("score")
    if score is not None and (not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score)):
        raise ValueError("score must be a finite number or null")
    if eligible and status != "ok":
        raise ValueError("only status=ok may be eligible")
    if status == "ok" and eligible and score is None:
        raise ValueError("eligible result requires a score")
    for key, expected, empty in (("metrics", dict, {}), ("checks", list, []), ("artifacts", list, [])):
        raw.setdefault(key, empty)
        if not isinstance(raw[key], expected):
            raise TypeError(f"{key} has the wrong type")
    for check in raw["checks"]:
        if not isinstance(check, dict) or not isinstance(check.get("passed"), bool):
            raise ValueError("each required check needs a boolean passed verdict")
        if eligible and not check["passed"]:
            raise ValueError("eligible result contains a failed required check")
    raw.setdefault("summary", "")
    if not isinstance(raw["summary"], str):
        raise TypeError("summary must be a string")
    profile = raw.get("profile")
    if not isinstance(profile, dict) or profile.get("status") not in {
        "ok", "skipped", "resource_wait", "error"
    }:
        raise ValueError("profile must contain status=ok|skipped|resource_wait|error")
    return raw


def run_judge(task: Task, worktree: Path, trial_dir: Path) -> dict[str, Any]:
    trial_dir.mkdir(parents=True, exist_ok=True)
    output = trial_dir / "result.tmp.json"
    argv = expand_argv(task.judge, task) + ["--candidate", str(worktree), "--output", str(output)]
    try:
        env = {**os.environ, "EVOX_RUN_ROOT": str(trial_dir.parents[1]),
               "EVOX_SOURCE_ROOT": os.environ.get(
                   "EVOX_SOURCE_ROOT", str(Path(__file__).resolve().parents[1])
               )}
        completed = subprocess.run(
            argv, cwd=worktree, env=env, capture_output=True, text=True,
            timeout=task.timeout, check=False,
        )
        (trial_dir / "stdout.log").write_text(completed.stdout)
        (trial_dir / "stderr.log").write_text(completed.stderr)
        if completed.returncode != 0:
            result = {"status": "error", "eligible": False, "score": None,
                      "metrics": {}, "checks": [], "artifacts": [],
                      "profile": {"status": "skipped"},
                      "summary": f"judge exited {completed.returncode}"}
        elif not output.exists():
            result = {"status": "error", "eligible": False, "score": None,
                      "metrics": {}, "checks": [], "artifacts": [],
                      "profile": {"status": "skipped"},
                      "summary": "judge did not write output"}
        else:
            result = validate_result(json.loads(output.read_text()))
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout or ""
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr or ""
        (trial_dir / "stdout.log").write_text(stdout)
        (trial_dir / "stderr.log").write_text(stderr)
        result = {"status": "error", "eligible": False, "score": None,
                  "metrics": {}, "checks": [], "artifacts": [],
                  "profile": {"status": "error"},
                  "summary": f"judge timed out after {task.timeout}s"}
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        result = {"status": "error", "eligible": False, "score": None,
                  "metrics": {}, "checks": [], "artifacts": [],
                  "profile": {"status": "error"},
                  "summary": f"invalid judge result: {exc}"}
    output.unlink(missing_ok=True)
    write_json(trial_dir / "result.json", result)
    return result


def snapshot_candidate(worktree: Path, trial_dir: Path) -> str:
    patch = subprocess.run(
        ["git", "diff", "--binary", "HEAD", "--"], cwd=worktree, capture_output=True, check=True
    ).stdout
    (trial_dir / "diff.patch").write_bytes(patch)
    digest = sha256(patch)
    (trial_dir / "candidate.sha256").write_text(digest + "\n")
    return digest
