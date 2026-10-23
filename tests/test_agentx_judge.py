import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


JUDGE = Path(__file__).parents[1] / "tasks/agentx_mi355x/judge.py"
RECIPE = "inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml"


def make_candidate(path: Path) -> Path:
    recipe = path / RECIPE
    recipe.parent.mkdir(parents=True)
    recipe.write_text("base: {schema: 2}\n")
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=path, check=True)
    subprocess.run(["git", "add", "."], cwd=path, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=path, check=True)
    return path


def make_runner(path: Path) -> Path:
    path.write_text(
        """#!/usr/bin/env python3
import argparse, hashlib, json, os, subprocess
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--candidate'); p.add_argument('--phase'); p.add_argument('--duration', type=int)
p.add_argument('--recipe'); p.add_argument('--concurrency', type=int); p.add_argument('--output')
a=p.parse_args(); tree=Path(a.candidate); out=Path(a.output)
head=subprocess.run(['git','-C',str(tree),'rev-parse','HEAD'],check=True,capture_output=True,text=True).stdout.strip()
digest=hashlib.sha256(head.encode())
digest.update(subprocess.run(['git','-C',str(tree),'diff','--binary','HEAD'],check=True,capture_output=True).stdout)
runtime={'hardware':'MI355X','gpu_count':4,'model':'deepseek-ai/DeepSeek-V4.1-Flash','model_revision':'2'*40,'dataset':'semianalysis_cc_traces_weka_062126','trace_revision':'3'*40,'agentx_version':'1.0.6','recipe':a.recipe,'concurrency':a.concurrency,'duration_s':a.duration,'random_seed':42,'source_sha256':digest.hexdigest(),'image_digest':'sha256:'+'1'*64,'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
out.mkdir(parents=True,exist_ok=True); (out/'runtime.json').write_text(json.dumps(runtime))
export={'metadata':{'submission_valid':not(os.environ.get('FAIL_SHORT') and a.phase=='short')},'was_cancelled':False,'run_info':{'random_seed':42},'request_count':{'avg':100},'error_request_count':{'avg':0},'output_token_throughput':{'avg':10 if a.phase=='short' else 20},'time_to_first_token':{'p99':30},'inter_token_latency':{'p99':4}}
art=out/'aiperf'; art.mkdir(); (art/'profile_export_aiperf.json').write_text(json.dumps(export))
"""
    )
    path.chmod(0o755)
    return path


def invoke(tmp_path: Path, trial: str = "0000", baseline: dict | None = None, **extra_env: str) -> dict:
    candidate = make_candidate(tmp_path / "candidate")
    runner = make_runner(tmp_path / "runner.py")
    run_root = tmp_path / "run"
    if baseline is not None:
        baseline_path = run_root / "trials/0000/result.json"
        baseline_path.parent.mkdir(parents=True)
        baseline_path.write_text(json.dumps({"metrics": baseline}))
    output = run_root / f"trials/{trial}/result.tmp.json"
    env = {
        **os.environ, "EVOX_AGENTX_RUNNER": str(runner),
        "EVOX_RUN_ROOT": str(run_root), **extra_env,
    }
    completed = subprocess.run(
        [sys.executable, str(JUDGE), "--candidate", str(candidate), "--output", str(output)],
        env=env, text=True, capture_output=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(output.read_text())


def test_agentx_score_comes_from_full_trace(tmp_path):
    result = invoke(tmp_path)
    assert result["status"] == "ok"
    assert result["eligible"] is True
    assert result["score"] == 20
    assert result["metrics"]["short"]["output_token_throughput"] == 10
    assert result["metrics"]["full"]["output_token_throughput"] == 20


def test_agentx_short_failure_skips_full_trace(tmp_path):
    result = invoke(tmp_path, FAIL_SHORT="1")
    assert result["status"] == "invalid"
    assert result["eligible"] is False
    assert result["score"] is None
    assert not (tmp_path / "run/trials/0000/agentx_mi355x/full").exists()


def test_agentx_nonbaseline_requires_locked_provenance(tmp_path):
    missing = invoke(tmp_path, trial="0001")
    assert missing["status"] == "invalid"
    assert missing["eligible"] is False


def test_agentx_nonbaseline_accepts_matching_provenance(tmp_path):
    runner = make_runner(tmp_path / "expected-runner.py")
    baseline = {
        "image_digest": "sha256:" + "1" * 64,
        "model_revision": "2" * 40,
        "trace_revision": "3" * 40,
        "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
    }
    runner.unlink()
    result = invoke(tmp_path, trial="0001", baseline=baseline)
    assert result["status"] == "ok"
    assert result["score"] == 20


def test_agentx_rejects_recipe_outside_candidate(tmp_path):
    candidate = make_candidate(tmp_path / "candidate")
    recipe = candidate / RECIPE
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "agentic.yaml").write_text("base: {schema: 2}\n")
    recipe.unlink()
    recipe.parent.rmdir()
    recipe.parent.symlink_to(outside, target_is_directory=True)
    runner = make_runner(tmp_path / "runner.py")
    output = tmp_path / "run/trials/0000/result.tmp.json"
    completed = subprocess.run(
        [sys.executable, str(JUDGE), "--candidate", str(candidate), "--output", str(output)],
        env={**os.environ, "EVOX_AGENTX_RUNNER": str(runner)},
        text=True, capture_output=True, check=False,
    )
    assert completed.returncode == 0
    assert json.loads(output.read_text())["status"] == "invalid"


def test_agentx_missing_runner_is_resource_wait(tmp_path):
    candidate = make_candidate(tmp_path / "candidate")
    output = tmp_path / "run/trials/0000/result.tmp.json"
    env = {key: value for key, value in os.environ.items() if key != "EVOX_AGENTX_RUNNER"}
    subprocess.run(
        [sys.executable, str(JUDGE), "--candidate", str(candidate), "--output", str(output)],
        env=env, check=True,
    )
    assert json.loads(output.read_text())["status"] == "resource_wait"
