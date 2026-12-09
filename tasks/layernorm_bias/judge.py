import argparse
import hashlib
import json
import os
import runpy
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument('--candidate', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
# pair.py has no package-local imports. Load the pinned source, not an ambient pip install.
source = Path(os.environ['RKV_ROOT']) / 'rocm_kernel_verifier/pair.py'
oracle = hashlib.sha256(source.read_bytes()).hexdigest()
if oracle != '11739fb20db2319ea03a78f40df98276b059c47f331ee239d9a55a0bfda8a5ef':
    raise ValueError('unexpected RKV pair oracle')
rkv = runpy.run_path(str(source))
file = a.candidate / 'tasks/layernorm_bias/candidate.py'
run = runpy.run_path(str(file))['run']
x = torch.randn(256, 1024, generator=torch.Generator().manual_seed(41))
bias = torch.zeros(1024)
edit = bias.clone()
edit[17] = 1
base = F.layer_norm(x.double(), (1024,))
y = rkv['Output']('y', base, edit.expand_as(x), 2e-5, 2e-5, torch.float32)
pair = rkv['Pair']((x, bias), (x, edit), 'bias_delta', (y,))
report = rkv['verify_pair'](pair, run, device='cuda')
passed = report['status'] == 'pass'
metrics = {'pair_sha256': oracle, 'candidate_file_sha256': hashlib.sha256(file.read_bytes()).hexdigest()}
score = None
if passed:
    x, bias = x.cuda(), edit.cuda()
    for _ in range(10):
        run(x, bias)
    samples = []
    for _ in range(9):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(50):
            run(x, bias)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 50)
    metrics['median_us'] = median(samples)
    score = 1 / metrics['median_us']
evidence = a.output.with_name('pair.json')
evidence.write_text(json.dumps(report, indent=2))
a.output.write_text(json.dumps(dict(status='ok' if report['status'] in ('pass', 'fail') else 'error',
    eligible=passed, score=score, metrics=metrics, checks=[dict(name='bias_delta', passed=passed)],
    artifacts=[str(evidence)], profile={'status': 'skipped'}, summary=report['status'])))
