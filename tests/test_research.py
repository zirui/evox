import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from evox.cli import run_campaign
from test_evox import make_task

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(shutil.which("pi") is None, reason="Pi is required for native research tests")


def pi_args():
    return ["pi", "--offline", "--approve", "--no-extensions", "--no-session",
            "--provider", "evox-test", "--model", "scripted", "-e", str(ROOT / "tests/research.ts")]


@pytest.mark.parametrize("command,marker", [("test-research", "QUEUE_TESTS_OK"),
                                          ("test-phases", "PHASE_TESTS_OK"), ("test-cancel", "CANCEL_TEST_OK")])
def test_queue_contract_and_native_cancellation(tmp_path, command, marker):
    run = tmp_path / "run"
    worktree = tmp_path / "worktree"
    run.mkdir()
    worktree.mkdir()
    (run / "state.json").write_text(json.dumps({"best_trial": 0}))
    (worktree / "value.py").write_text("VALUE = 1\n")
    env = {**os.environ, "PI_CODING_AGENT_DIR": str(tmp_path / "pi"), "EVOX_ROOT": str(ROOT),
           "EVOX_WORKTREE": str(worktree), "EVOX_RUN_DIR": str(run), "EVOX_RESEARCHERS": "3",
           "EVOX_EVAL_PREFIX": "evox eval", "EVOX_TEST_SCENARIO": "cancel" if command == "test-cancel" else "complete"}
    result = subprocess.run([*pi_args(), "--print", f"/{command}"], cwd=ROOT, env=env,
                            text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert marker in result.stdout + result.stderr, result.stdout + result.stderr
    expected = "VALUE = 2\n" if command == "test-phases" else "VALUE = 1\n"
    assert (worktree / "value.py").read_text() == expected


@pytest.mark.parametrize("scenario,status", [("complete", "complete"), ("overlap", "complete"),
                                            ("boundary", "complete"), ("single", None), ("length", "error"),
                                            ("turn-limit", "error"), ("timeout", "timeout")])
def test_native_swarm_to_writer_to_formal_judge(tmp_path, monkeypatch, scenario, status):
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "pi"))
    monkeypatch.setenv("EVOX_TEST_SCENARIO", scenario)
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    task = make_task(tmp_path, budget=1)
    width = 1 if scenario == "single" else 3
    task = replace(task, primary_command=tuple([
        *pi_args(), "--mode", "json", "-e", str(ROOT / ".pi/delegate.ts"),
        "--tools", "read,bash,delegate" + (",swarm" if width > 1 else ""), "{prompt}",
    ]))
    run = tmp_path / "run"
    run_campaign(task, run, "Improve the measured value", False, researchers=width)
    state = json.loads((run / "state.json").read_text())
    assert state["consumed"] == 1 and state["best_score"] == 2 and state["best_trial"] == 1
    assert len((run / "history.jsonl").read_text().splitlines()) == 2
    assert (run / "worktree/value.py").read_text() == "VALUE = 2\n"
    assert (run / "worktree/protected.txt").read_text() == "fixed\n"
    if scenario == "single":
        assert not (run / "research").exists()
        return
    phase = run / "research/0001"
    queue = json.loads((phase / "queue.json").read_text())
    assert queue["best_trial"] == 0 and queue["status"] == status
    assert all(unit["status"] != "claimed" for unit in queue["units"])
    assert "score" not in queue and "eligible" not in queue
    if scenario in {"complete", "overlap", "boundary"}:
        assert len(queue["units"]) == 3  # Two seeds plus a peer-discovered, deduplicated follow-up.
        assert all(unit["status"] == "done" for unit in queue["units"])
        assert all(Path(unit["report"]).is_file() for unit in queue["units"])
    else:
        assert any(unit["status"] == "open" for unit in queue["units"])
    assert len(list(phase.glob("researcher-*.md"))) == 3
    events = [json.loads(line) for line in (phase / "events.jsonl").read_text().splitlines()]
    assert [event["seq"] for event in events] == list(range(1, len(events) + 1))
    if scenario == "overlap":
        active = set()
        peak = 0
        for event in events:
            if event["action"] == "claim":
                active.add(event["agent"])
                peak = max(peak, len(active))
            elif event["action"] in {"complete", "release"}:
                active.discard(event["agent"])
        assert peak == width  # All three real SDK sessions claimed before the barrier opened.
    if scenario == "boundary":
        transcript = [json.loads(line) for line in (run / "agent.stdout.log").read_text().splitlines()]
        swarm = next(event for event in transcript if event.get("type") == "tool_execution_end"
                     and event.get("toolName") == "swarm")
        assert all(not peer["isError"] for peer in swarm["result"]["details"]["researchers"])
    if scenario in {"length", "turn-limit"}:
        assert any(event["action"] == "release" for event in events)
    patch = (run / "trials/0001/diff.patch").read_text()
    assert "research/" not in patch and "protected.txt" not in patch
    assert "Consumed budget: 1/1" in (run / "summary.md").read_text()
