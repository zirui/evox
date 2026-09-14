from __future__ import annotations

import shlex
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class Task:
    path: Path
    name: str
    goal: str
    repo: Path
    base: str
    budget: int
    writable: tuple[str, ...]
    judge: tuple[str, ...]
    primary_command: tuple[str, ...] | None
    timeout: int


def load_task(path: str | Path) -> Task:
    path = Path(path).resolve()
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    required = ("schema_version", "name", "goal", "repo", "budget", "writable", "judge")
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"missing task fields: {', '.join(missing)}")
    if raw["schema_version"] != 1:
        raise ValueError("schema_version must be 1")
    if not isinstance(raw["judge"], list) or not all(isinstance(x, str) for x in raw["judge"]):
        raise ValueError("judge must be an argv list")
    primary = raw.get("primary_command")
    if primary is not None and (not isinstance(primary, list) or not all(isinstance(x, str) for x in primary)):
        raise ValueError("primary_command must be an argv list")
    writable = raw["writable"]
    if not isinstance(writable, list) or not writable:
        raise ValueError("writable must be a non-empty list")
    for pattern in writable:
        pure = PurePosixPath(pattern)
        if not isinstance(pattern, str) or pure.is_absolute() or ".." in pure.parts:
            raise ValueError(f"unsafe writable pattern: {pattern!r}")
    budget = raw["budget"]
    timeout = raw.get("timeout", 3600)
    if not isinstance(budget, int) or budget < 1:
        raise ValueError("budget must be a positive integer")
    if not isinstance(timeout, int) or timeout < 1:
        raise ValueError("timeout must be a positive integer")
    guide = path.with_name("task.md")
    if not guide.is_file():
        raise ValueError(f"task guide not found: {guide}")
    repo = Path(raw["repo"])
    if not repo.is_absolute():
        repo = (path.parent / repo).resolve()
    if not (repo / ".git").exists():
        raise ValueError(f"repo is not a git checkout: {repo}")
    return Task(
        path=path,
        name=str(raw["name"]),
        goal=str(raw["goal"]),
        repo=repo,
        base=str(raw.get("base", "HEAD")),
        budget=budget,
        writable=tuple(writable),
        judge=tuple(raw["judge"]),
        primary_command=tuple(primary) if primary else None,
        timeout=timeout,
    )


def expand_argv(argv: tuple[str, ...], task: Task, **values: str) -> list[str]:
    fields = {"task_dir": str(task.path.parent), **values}
    return [part.format(**fields) for part in argv]


def command_text(argv: list[str]) -> str:
    return shlex.join(argv)
