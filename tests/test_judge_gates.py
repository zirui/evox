import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from evox.cli import _create_run, evaluate
from evox.judge import validate_result
from evox.task import load_task
from test_evox import make_task


@pytest.mark.parametrize('passed', [False, None, 'yes'])
def test_eligible_requires_passing_checks(passed):
    with pytest.raises(ValueError, match='check'):
        validate_result({'status': 'ok', 'eligible': True, 'score': 2,
                         'profile': {'status': 'skipped'}, 'checks': [{'passed': passed}]})


def test_outer_timeout_consumes_budget(tmp_path):
    task = make_task(tmp_path)
    with task.path.open('a') as f:
        f.write('timeout = 1\n')
    run = tmp_path / 'run'
    state = _create_run(load_task(task.path), run)
    (Path(state['worktree']) / 'value.py').write_text('import time; time.sleep(10); VALUE = 2')
    result = evaluate(run, 'hung candidate')
    assert (result['status'], result['remaining']) == ('error', 2)


@pytest.mark.parametrize(('phase', 'expected'), [
    ('validation', 'error'), ('profile', 'error'), ('unavailable', 'resource_wait'),
])
def test_rmsnorm_distinguishes_timeout_from_missing_resources(tmp_path, monkeypatch, phase, expected):
    judge = Path(__file__).parents[1] / 'tasks/rmsnorm_bwd/judge.py'
    output = tmp_path / 'result.json'
    monkeypatch.setattr(sys, 'argv', [str(judge), '--candidate', str(tmp_path), '--output', str(output)])
    monkeypatch.setattr(shutil, 'which', lambda name: name)
    monkeypatch.syspath_prepend(str(tmp_path))
    for env, marker in [('KERNEL_EVALS_ROOT', 'kernel_evals/evaluator.py'),
                        ('AUTO_KERNEL_ROOT', 'autokernel/tools/validate_kernel_evals.py'),
                        ('ROCPROF_SKILL_ROOT', 'helpers/profile_runner.py')]:
        monkeypatch.setenv(env, str(tmp_path))
        path = tmp_path / marker
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    def validate(argv, **kwargs):
        if phase == 'validation':
            raise subprocess.TimeoutExpired(argv, kwargs['timeout'])
        result = {'status': 'RESOURCE_WAIT' if phase == 'unavailable' else 'ok', 'correct': True}
        Path(argv[-1]).write_text(json.dumps(result))
        return subprocess.CompletedProcess(argv, 0, '', '')

    def profile(**kwargs):
        assert phase == 'profile'
        raise subprocess.TimeoutExpired(kwargs['command'], kwargs['timeout_s'])

    monkeypatch.setattr(subprocess, 'run', validate)
    monkeypatch.setitem(sys.modules, 'profile_runner', SimpleNamespace(run_rocprof_profile=profile))
    assert runpy.run_path(str(judge))['main']() == 0
    result = validate_result(json.loads(output.read_text()))
    assert (result['status'], result['eligible'], result['score']) == (expected, False, None)
