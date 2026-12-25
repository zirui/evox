import json
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from evox.cli import _create_run, _task_path, evaluate, main, run_campaign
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
    assert "completed peer trials" not in argv[-1]

    own, peer = tmp_path / "own run", tmp_path / "peer run"
    assert main(["run", "optimize", "--task", str(task.path), "--run-dir", str(own),
                 "--peer", str(peer), "--dry-run"]) == 0
    preview, _ = json.JSONDecoder().raw_decode(capsys.readouterr().out)
    command = next(line for line in preview["argv"][-1].splitlines() if "-m evox board" in line)
    assert shlex.split(command)[1:] == ["-m", "evox", "board", "--run", str(own), "--", str(peer)]
    assert not own.exists() and not peer.exists()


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


def test_board_and_compare_isolated_campaigns(tmp_path, monkeypatch, capsys):
    task = make_task(tmp_path)
    judge = task.path.with_name("judge.py")
    judge.write_text(judge.read_text().replace("'eligible':status=='ok'", "'eligible':status=='ok' and v != 4"))
    primary = tmp_path / "primary.py"
    primary.write_text("""import json, os, shlex, subprocess, sys, time
from pathlib import Path

run = Path.cwd().parent
layout = run.name == 'layout'
peer = run.parent / ('reduction' if layout else 'layout')
board = os.environ['EVOX_BOARD_COMMAND']
assert board in sys.argv[-1]
judge = shlex.split(os.environ['EVOX_EVAL_PREFIX']) + ['--hypothesis', run.name]
Path('value.py').write_text(f'VALUE = {2 if layout else 4}\\n')
if layout:
    subprocess.run(judge, check=True)
    (run / 'evaluated').touch()
marker = peer / ('seen' if layout else 'evaluated')
for _ in range(200):
    if marker.exists():
        break
    time.sleep(0.05)
else:
    raise RuntimeError('campaigns did not overlap')
if not layout:
    assert not (peer / 'summary.md').exists()
    row, = json.loads(subprocess.check_output(shlex.split(board)))['peers'][0]['trials']
    assert row['hypothesis'] == 'layout' and row['score'] == 2.0
    assert json.loads(Path(row['result']).read_text())['eligible'] is True
    subprocess.run(judge, check=True)
    (run / 'seen').touch()
""")
    with task.path.open("a") as handle:
        handle.write(f'primary_command = {json.dumps([sys.executable, str(primary)])}\n')
    task = load_task(task.path)
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1]))
    runs = [tmp_path / name for name in ("layout", "reduction")]
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(run_campaign, task, path, path.name, False, peers=(peer,))
                for path, peer in zip(runs, reversed(runs))]
        for job in jobs:
            job.result()

    args = ["compare", *map(str, runs)]
    assert main(args) == 0
    left, right = json.loads(capsys.readouterr().out)["runs"]
    assert [row["baseline"]["score"] for row in (left, right)] == [1.0, 1.0]
    assert (left["best"]["trial"], left["best"]["score"]) == (1, 2.0)
    assert (right["best"]["trial"], right["best"]["score"]) == (0, 1.0)
    assert json.loads(Path(left["best"]["result"]).read_text())["eligible"] is True
    rejected = json.loads((runs[1] / "trials/0001/result.json").read_text())
    assert rejected["score"] == 4.0 and not rejected["eligible"]
    assert (task.repo / "value.py").read_text() == "VALUE = 1\n"
    assert (runs[0] / "worktree/value.py").read_text() == "VALUE = 2\n"
    assert (runs[1] / "worktree/value.py").read_text() == "VALUE = 1\n"

    state_path = runs[1] / "state.json"
    state = json.loads(state_path.read_text())
    for change in ({"base_commit": "different"}, {"trusted_hashes": {}}):
        state_path.write_text(json.dumps({**state, **change}))
        assert main(args) == 1
        assert "different base or trusted task files" in capsys.readouterr().err


def test_board_filters_peers_and_inflight_history(tmp_path, capsys):
    task = make_task(tmp_path)
    own, peer, waiting, different = [tmp_path / name for name in ("own", "peer", "waiting", "different")]
    _create_run(task, own)
    _create_run(task, peer)
    evaluate(peer, "unchanged candidate")
    (peer / "worktree/value.py").write_text("VALUE = 0\n")
    evaluate(peer, "regression")
    with (peer / "history.jsonl").open("a") as history:
        history.write('{"trial":3,"result":"trials/0003/result.json"}\n{"trial":4,')
    (task.path.parent / "task.md").write_text("Different guide.\n")
    _create_run(task, different)

    own_state = (own / "state.json").read_bytes()
    assert main(["board", "--run", str(own), *map(str, (peer, waiting, different))]) == 0
    ready, absent, incompatible = json.loads(capsys.readouterr().out)["peers"]
    assert ready["status"] == "ready"
    assert [(row["hypothesis"], row["status"], row["score"]) for row in ready["trials"]] == [
        ("unchanged candidate", "invalid", None), ("regression", "ok", 0.0),
    ]
    assert (absent["status"], absent["trials"]) == ("waiting", [])
    assert (incompatible["status"], incompatible["trials"]) == ("incompatible", [])
    assert (own / "state.json").read_bytes() == own_state


def test_swarm_campaign(tmp_path):
    task = make_task(tmp_path)
    (task.repo / "evox.py").write_text("raise RuntimeError('stale candidate CLI')")
    git(task.repo, "add", "evox.py")
    git(task.repo, "commit", "-qm", "old CLI")
    primary = tmp_path / "primary.py"
    primary.write_text('''import json, os, shlex, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

a, b = map(Path, json.loads(os.environ["EVOX_WORKERS"]))
board = shlex.split(os.environ["EVOX_BOARD_COMMAND"])
judge = shlex.split(os.environ["EVOX_EVAL_PREFIX"]) + ["--next"]
assert 'persistent writers' in sys.argv[-1]
with (a.parent / 'usage.jsonl').open('w') as f:
    for role, price in [('primary', 0.25), ('worker-1', 0), ('worker-2', 0.01)]:
        print(json.dumps(dict(role=role, usage=dict(totalTokens=100, cost=dict(total=price)))), file=f)

def post(cwd, *args):
    return json.loads(subprocess.check_output(board + list(args), cwd=cwd))

with ThreadPoolExecutor(2) as pool:
    list(pool.map(lambda cwd: post(cwd, "--post", cwd.name), [a, b]))
snapshot = post(a)
assert {p["author"] for p in snapshot["posts"]} == {1, 2}
peer, = snapshot['peers']
assert peer['claims'][0]['support'] == [0] and not peer['trials']
(a / "value.py").write_text("VALUE = 4")
(b / "value.py").write_text("VALUE = 5")
post(b, "--post", "independent", "--bid", "1")
post(a, "--post", "higher bid", "--reply", "1", "--bid", "2")
assert json.loads(subprocess.check_output(judge))["worker"] == 1
assert (b / "value.py").read_text() == "VALUE = 5"
second = json.loads(subprocess.check_output(judge))
assert second["parent"] == 0 and second["best_score"] == 5
post(a, "--sync")
assert (a / "value.py").read_text() == "VALUE = 5"
(a / "value.py").write_text("VALUE = 6")
post(a, "--post", "build on b", "--bid", "1")
third = json.loads(subprocess.check_output(judge))
assert third["parent"] == 2 and third["remaining"] == 0
assert [t["parent"] for t in post(b)["trials"]] == [None, 0, 0, 2]
''')
    with task.path.open("a") as handle:
        handle.write(f'primary_command = {json.dumps([sys.executable, str(primary)])}\n')
    run = tmp_path / "swarm run"
    peer = tmp_path / "previous run"
    _create_run(load_task(task.path), peer, swarm=2)
    assert main(["board", "--run", str(peer), "--post", "measured", "--evidence", "0"]) == 0
    run_campaign(load_task(task.path), run, "increase", False, swarm=2, peers=(peer,))
    state = json.loads((run / "state.json").read_text())
    assert [w["credits"] for w in state["workers"]] == [5, 7]
    assert state["posts"][3]["reply"] == 1
    summary = (run / "summary.md").read_text()
    assert "Model calls: 3; tokens (including cache): 300" in summary
    assert "$0.260000 (2/3 priced)" in summary
    assert (run / "worktree/value.py").read_text() == "VALUE = 6"
    assert (task.repo / "value.py").read_text() == "VALUE = 1\n"
    with pytest.raises(RuntimeError, match="budget exhausted"):
        evaluate(run, None)


def test_evidence_corrections_and_archive(tmp_path, monkeypatch, capsys):
    run = tmp_path / "memory"
    _create_run(make_task(tmp_path), run, swarm=2)

    def board(*args, error=False):
        assert main(["board", "--run", str(run), *args]) == int(error)
        output = capsys.readouterr()
        return output.err if error else json.loads(output.out)

    monkeypatch.chdir(run / "worker-1")
    board("--post", "faster", "--evidence", "0", "0")
    board("--post", "faster", "--evidence", "0")
    board("--post", "confirm", "--supports", "1", "--evidence", "0")
    claim, = board()["claims"]
    assert claim["status"] == "supported" and claim["support"] == [0] and claim["ids"] == [1, 2]
    monkeypatch.chdir(run / "worker-2")
    assert "author" in board("--retract", "1", error=True)
    board("--post", "counter", "--refutes", "1", error=True)
    board("--post", "counter", "--refutes", "1", "--evidence", "9", error=True)
    Path("value.py").write_text("VALUE = 0")
    board("--post", "slow", "--bid", "1")
    evaluate(run, None)
    board("--post", "counter", "--refutes", "1", "--evidence", "1")
    delta = board("--since", "4", "--after-trial", "0")
    assert [p["id"] for p in delta["posts"]] == [5]
    assert [t["trial"] for t in delta["trials"]] == [1]
    assert delta["claims"] == board("--disputed")["claims"]
    assert delta["claims"][0]["status"] == "disputed" and delta["claims"][0]["counter"] == [1]
    unchanged = board("--since", str(delta["cursor"]), "--after-trial", str(delta["attempts"]))
    assert not any(unchanged[k] for k in ("posts", "trials", "claims"))
    board("--retract", "5")
    assert board("--since", "5")["claims"][0]["status"] == "supported"
    assert not board("--disputed")["claims"]
    board("--retract", "5", error=True)
    board("--post", "pending", "--bid", "1")
    for i in range(20):
        board("--post", f"note {i}")
    hot = board()
    assert len(hot["posts"]) == 17 and hot["posts"][0]["id"] == 7
    assert len(board("--all")["posts"]) == 27
    board("--retract", "7")
    assert board()["workers"][1]["pending"] is None
    monkeypatch.chdir(run / "worker-1")
    board("--retract", "1")
    board("--retract", "2")
    assert board("--since", "28")["claims"][0]["status"] == "retracted"
    assert board("--all")["posts"][0]["text"] == "faster"
    board("--since", "31", error=True)
    board("--post", "untested")
    board("--post", "measured", "--supports", "31", "--evidence", "1")
    board("--retract", "32")
    assert board("--since", "32")["claims"][0]["status"] == "hypothesis"


def test_scope_and_peer_knowledge(tmp_path, monkeypatch, capsys):
    task = make_task(tmp_path)
    judge = task.path.with_name("judge.py")
    judge.write_text(judge.read_text().replace("'metrics':", "'memory_scope':str(v),'metrics':"))
    own, peer = tmp_path / "own", tmp_path / "peer"
    _create_run(task, own, swarm=2)
    _create_run(task, peer, swarm=2)
    board = ["board", "--run", str(peer)]
    assert main(board + ["--post", "finding", "--evidence", "0"]) == 0
    capsys.readouterr()
    read = ["board", "--run", str(own), str(peer)]
    assert main(read) == 0
    report, = json.loads(capsys.readouterr().out)["peers"]
    assert report["claims"][0]["support"] == [0]
    assert main(read + ["--retract", "1"]) == 1
    monkeypatch.chdir(peer / "worker-1")
    Path("value.py").write_text("VALUE = 2")
    assert main(board + ["--post", "new scope", "--bid", "1"]) == 0
    evaluate(peer, None)
    assert main(board + ["--post", "stale", "--evidence", "0"]) == 1
    capsys.readouterr()
    assert main(board) == 0
    hot = json.loads(capsys.readouterr().out)
    assert not hot["claims"] and not hot["posts"] and hot["scope"] == "2"
    assert main(board + ["--all"]) == 0
    assert json.loads(capsys.readouterr().out)["claims"][0]["stale"]
    assert main(read) == 0
    assert json.loads(capsys.readouterr().out)["peers"][0]["status"] == "incompatible"
    (peer / "trials/0001/result.json").write_text("{}")
    assert main(board + ["--post", "tampered", "--evidence", "1"]) == 1


def test_swarm_active_writer_and_posts_during_judge(tmp_path, monkeypatch):
    from threading import Event
    import evox.cli as cli

    run = tmp_path / "run"
    _create_run(make_task(tmp_path), run, swarm=2)
    board = ["board", "--run", str(run), "--post", "candidate"]
    for worker in (1, 2):
        monkeypatch.chdir(run / f"worker-{worker}")
        Path("value.py").write_text(f"VALUE = {worker + 3}")
        assert main(board + ["--bid", str(worker)]) == 0

    started, posted = Event(), Event()
    judge = cli.run_judge

    def slow(*args):
        started.set()
        assert posted.wait(5)
        return judge(*args)

    monkeypatch.setattr(cli, "run_judge", slow)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(evaluate, run, None, [1])
        assert started.wait(5)
        assert main(board + ["--bid", "3"]) == 0
        monkeypatch.chdir(run / "worker-1")
        assert main(board + ["--bid", "2"]) == 1
        posted.set()
        assert first.result()["worker"] == 1
    second = evaluate(run, None, [2])
    assert second["bid"] == 3 and second["parent"] == 0
    assert (second["bidders"], second["price"]) == (1, 1)


def test_swarm_wait_ties_and_invalid(tmp_path, monkeypatch):
    run = tmp_path / "run"
    _create_run(make_task(tmp_path), run, swarm=2)
    board = ["board", "--run", str(run), "--post", "candidate"]
    assert main(board + ["--bid", "1"]) == 1
    monkeypatch.chdir(run / "worker-2")
    assert main(board + ["--bid", "4"]) == 1
    assert main(board + ["--reply", "1"]) == 1
    Path("value.py").write_text("VALUE = 3")
    assert main(board + ["--bid", "2"]) == 0
    monkeypatch.chdir(run / "worker-1")
    assert main(board + ["--bid", "2"]) == 0
    with pytest.raises(ValueError, match="requires --next"):
        evaluate(run, "bypass")
    wait = evaluate(run, None)
    assert wait["worker"] == 2 and wait["status"] == "resource_wait"
    assert wait["remaining"] == 3 and wait["price"] == 0
    assert main(board + ["--refutes", "1", "--evidence", "1"]) == 1
    monkeypatch.chdir(run / "worker-2")
    assert Path("value.py").read_text() == "VALUE = 3"
    assert main(["board", "--run", str(run), "--sync"]) == 0
    invalid = evaluate(run, None)
    assert invalid["worker"] == 1 and invalid["status"] == "invalid"
    state = json.loads((run / "state.json").read_text())
    assert [w["credits"] for w in state["workers"]] == [3, 4]
    assert main(["board", "--run", str(run), "--sync", "2"]) == 1
    assert state["best_trial"] == 0
    with pytest.raises(ValueError, match="no pending"):
        evaluate(run, None)


def test_historical_parent_rewards_and_price(tmp_path, monkeypatch):
    run = tmp_path / "run"
    _create_run(make_task(tmp_path), run, swarm=2)
    board = ["board", "--run", str(run)]
    for worker, value, bid in [(1, 2, 3), (2, 0, 1)]:
        monkeypatch.chdir(run / f"worker-{worker}")
        Path("value.py").write_text(f"VALUE = {value}")
        assert main(board + ["--post", "try", "--bid", str(bid)]) == 0
    first = evaluate(run, None)
    assert (first["bid"], first["price"], first["bidders"]) == (3, 2, 2)
    assert evaluate(run, None)["best_trial"] == 1
    monkeypatch.chdir(run / "worker-1")
    assert main(board + ["--sync", "0"]) == 0
    assert Path("value.py").read_text() == "VALUE = 1\n"
    assert main(board + ["--sync", "2"]) == 0
    assert Path("value.py").read_text() == "VALUE = 0"
    Path("value.py").write_text("VALUE = 5")
    assert main(board + ["--post", "build on regression", "--bid", "3"]) == 0
    (run / "trials/0001/diff.patch").write_text("corrupt")
    assert main(board + ["--sync", "1"]) == 1
    assert main(board + ["--sync", "9"]) == 1
    last = evaluate(run, None)
    assert (last["parent"], last["best_trial"], last["price"]) == (2, 3, 1)
    state = json.loads((run / "state.json").read_text())
    assert [w["credits"] for w in state["workers"]] == [5, 6]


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
