import json
import subprocess
from pathlib import Path

import pytest

from evox.cli import _create_run, _task_path, evaluate, run_campaign
from evox.judge import path_allowed, validate_result
from evox.task import load_task


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def make_task(tmp_path: Path, *, budget: int = 3):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    (repo / "value.py").write_text("VALUE = 1\n")
    (repo / "protected.txt").write_text("fixed\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")

    task_dir = tmp_path / "task"
    task_dir.mkdir()
    judge = task_dir / "judge.py"
    judge.write_text(
        "import argparse,json\n"
        "from pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--candidate'); p.add_argument('--output'); a=p.parse_args()\n"
        "ns={}; exec((Path(a.candidate)/'value.py').read_text(),ns); v=ns['VALUE']\n"
        "status='resource_wait' if v == 3 else 'ok'\n"
        "r={'status':status,'eligible':status=='ok','score':float(v) if status=='ok' else None,'metrics':{'value':v},'checks':[],'artifacts':[],'profile':{'status':'skipped'},'summary':status}\n"
        "Path(a.output).write_text(json.dumps(r))\n"
    )
    (task_dir / "task.md").write_text("Increase value.\n")
    task_file = task_dir / "task.toml"
    task_file.write_text(
        f'schema_version = 1\nname = "test"\ngoal = "increase value"\nrepo = "{repo}"\n'
        f'budget = {budget}\nwritable = ["value.py", "generated.py"]\njudge = ["python", "{{task_dir}}/judge.py"]\n'
    )
    return load_task(task_file)


def test_builtin_task_is_inferred_from_problem():
    assert _task_path(None, "optimize rmsnorm_bwd on MI355X").parent.name == "rmsnorm_bwd"


def test_default_primary_loads_only_campaign_extension(tmp_path, capsys):
    task = make_task(tmp_path)
    run_campaign(task, tmp_path / "dry-run", "optimize", dry_run=True)
    argv = json.loads(capsys.readouterr().out)["argv"]
    pi_dir = Path(__file__).parents[1] / ".pi"
    extension = pi_dir / "delegate.ts"
    assert extension.is_file()
    assert not (pi_dir / "extensions/delegate.ts").exists()
    assert argv[argv.index("--no-extensions") + 1:][:2] == ["-e", str(extension)]


@pytest.mark.parametrize("width", [1, 3])
def test_swarm_cli_selects_research_tool(tmp_path, capsys, width):
    from evox.cli import main

    task = make_task(tmp_path)
    assert main(["optimize", "--task", str(task.path), "-n", str(width), "--dry-run"]) == 0
    plan, _ = json.JSONDecoder().raw_decode(capsys.readouterr().out)
    argv = plan["argv"]
    tools = argv[argv.index("--tools") + 1].split(",")
    assert ("swarm" in tools) == (width > 1)
    assert (f"Up to {width} read-only researchers" in argv[-1]) == (width > 1)


def test_invalid_swarm_width_does_not_create_run(tmp_path):
    run = tmp_path / "run"
    with pytest.raises(ValueError, match="positive"):
        run_campaign(make_task(tmp_path), run, "optimize", False, researchers=0)
    assert not run.exists()


def test_nonzero_primary_exit_fails_campaign(tmp_path):
    task = make_task(tmp_path)
    with task.path.open("a") as handle:
        handle.write('primary_command = ["python", "-c", "raise SystemExit(7)"]\n')
    task = load_task(task.path)
    run_dir = tmp_path / "failed-run"
    with pytest.raises(RuntimeError, match="primary command failed with exit code 7"):
        run_campaign(task, run_dir, "optimize", dry_run=False)
    summary = (run_dir / "summary.md").read_text()
    assert "Primary exit code: 7" in summary
    assert "Trial status: {'ok': 1, 'invalid': 0, 'resource_wait': 0, 'error': 0}" in summary
    assert "Judge time:" in summary
    assert "Improvements: 0" in summary
    assert "Trial span: 0.000s" in summary


def test_zero_exit_without_candidate_trial_fails_campaign(tmp_path):
    task = make_task(tmp_path)
    with task.path.open("a") as handle:
        handle.write(
            "primary_command = [\"python\", \"-c\", "
            "\"import os; assert os.environ['EVOX_SOURCE_ROOT']\"]\n"
        )
    task = load_task(task.path)
    run_dir = tmp_path / "empty-run"
    with pytest.raises(RuntimeError, match="completed without a candidate trial"):
        run_campaign(task, run_dir, "optimize", dry_run=False)
    assert "Consumed budget: 0/3" in (run_dir / "summary.md").read_text()


def test_task_validation(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text('schema_version = 2\nname = "x"\n')
    with pytest.raises(ValueError, match="missing task fields"):
        load_task(path)


def test_result_and_glob_validation():
    valid = {"status": "ok", "eligible": True, "score": 2.0,
             "profile": {"status": "skipped"}}
    assert validate_result(valid)["score"] == 2.0
    with pytest.raises(ValueError, match="finite"):
        validate_result({**valid, "score": float("nan")})
    with pytest.raises(ValueError, match="profile"):
        validate_result({"status": "ok", "eligible": True, "score": 1.0})
    assert path_allowed("src/a/b.py", ("src/**",))
    assert not path_allowed("tests/a.py", ("src/**",))


def test_judge_preserves_explicit_source_root(tmp_path, monkeypatch):
    task = make_task(tmp_path)
    judge = task.path.with_name("judge.py")
    judge.write_text(
        "import os\nassert os.environ.get('EVOX_SOURCE_ROOT') == '/source/root'\n"
        + judge.read_text()
    )
    monkeypatch.setenv("EVOX_SOURCE_ROOT", "/source/root")
    _create_run(task, tmp_path / "run")


def test_prejudge_invalid_has_zero_judge_duration(tmp_path):
    task = make_task(tmp_path)
    run_dir = tmp_path / "run"
    _create_run(task, run_dir)
    record = evaluate(run_dir, "no change")
    assert record["status"] == "invalid"
    assert record["judge_duration_s"] == 0


def test_baseline_evaluate_guard_and_resource_wait(tmp_path):
    task = make_task(tmp_path)
    run_dir = tmp_path / "run"
    state = _create_run(task, run_dir)
    assert state["best_score"] == 1.0
    baseline = json.loads((run_dir / "history.jsonl").read_text().splitlines()[0])
    assert baseline["evaluated_at"].endswith("+00:00")
    assert baseline["judge_duration_s"] >= 0

    worktree = Path(state["worktree"])
    (worktree / "value.py").write_text("VALUE = 2\n")
    (worktree / "generated.py").write_text("# generated candidate file\n")
    first = evaluate(run_dir, "increase to two")
    assert first["score"] == 2.0
    assert first["best_trial"] == 1
    assert "generated.py" in (run_dir / "trials/0001/diff.patch").read_text()

    (worktree / "value.py").write_text("VALUE = 3\n")
    waiting = evaluate(run_dir, "needs unavailable resource")
    assert waiting["status"] == "resource_wait"
    assert waiting["remaining"] == 2

    (worktree / "protected.txt").write_text("changed\n")
    blocked = evaluate(run_dir, "touch protected file")
    assert blocked["status"] == "invalid"
    assert "outside" in json.loads((run_dir / blocked["result"]).read_text())["summary"]
    history = [json.loads(line) for line in (run_dir / "history.jsonl").read_text().splitlines()]
    assert len(history) == 4
    assert all(row["evaluated_at"].endswith("+00:00") for row in history)
    assert all(row["judge_duration_s"] >= 0 for row in history)
    assert history[-1]["judge_duration_s"] == 0
    blocked_result = json.loads((run_dir / history[-1]["result"]).read_text())
    assert "evaluated_at" not in blocked_result
    assert "judge_duration_s" not in blocked_result
