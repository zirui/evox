import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from timeit import repeat
from types import SimpleNamespace

from tokenizers import Tokenizer

p = argparse.ArgumentParser()
p.add_argument('--candidate', required=True, type=Path)
p.add_argument('--output', required=True, type=Path)
a = p.parse_args()
root = a.candidate.resolve()
checker = Path(os.environ['VERIFY_INFRA_ROOT']) / 'target_mask/check.py'
tokenizer = Path(os.environ['SFT_TOKENIZER'])
oracle = hashlib.sha256(checker.read_bytes()).hexdigest()
if oracle != 'd1b04a43c9c6d37a83902ccb6d91e1974654c243d59d075eb893950e84e593ad':
    raise ValueError('unexpected mask oracle')
expected_tokenizer = '41f3bf64213da8c012d8bd0871a58a1fdf70463e8f08f110ddbb1082f529f669'
proc = subprocess.run([sys.executable, '-I', str(checker), '--candidate', str(root), '--tokenizer',
                       str(tokenizer), '--pad-id', '100001'], stdout=subprocess.PIPE, text=True)
report = json.loads(proc.stdout)
if report['tokenizer_sha256'] != expected_tokenizer or report['root'] != str(root):
    raise ValueError('unexpected fixture or source root')
checks = [{'name': c['case'] + '/' + c['path'], 'passed': c['status'] == 'pass'} for c in report['checks']]
expected = {c + '/' + p for c in ('answer_truncated', 'exact_fit', 'padded') for p in ('packed', 'non_packed')}
if {c['name'] for c in checks} != expected or len(checks) != len(expected):
    raise ValueError('incomplete target mask report')
passed = all(c['passed'] for c in checks)
if proc.returncode != int(not passed):
    raise ValueError('mask report and exit disagree')
evidence = a.output.with_name('mask.json')
evidence.write_text(proc.stdout)
metrics = {'oracle_sha256': oracle}
score = None
if passed:
    sys.path.insert(0, str(root))
    from primus.backends.megatron.sft.formatters import create_formatter
    from primus.backends.megatron.sft.preprocessing import normalize_sft_sample, tokenize_formatted_sft_sample

    hf = Tokenizer.from_file(str(tokenizer))
    tok = SimpleNamespace(tokenize=lambda s: hf.encode(s).ids, pad=100001)
    text = create_formatter('alpaca').format_sample(normalize_sft_sample({'instruction': 'Reply.', 'output': '~~'}))
    def step():
        tokenize_formatted_sft_sample(text, tok, 128)
    step()
    score = 100 / median(repeat(step, number=100, repeat=7))
    metrics['rows_per_s'] = score
a.output.write_text(json.dumps(dict(status='ok', eligible=passed, score=score, metrics=metrics, checks=checks,
    artifacts=[str(evidence)], profile={'status': 'skipped'}, summary='Fixed Alpaca target alignment')))
