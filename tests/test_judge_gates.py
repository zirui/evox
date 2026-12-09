from pathlib import Path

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
