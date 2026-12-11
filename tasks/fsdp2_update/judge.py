"""Gate a timed Primus training window on a verified, equal-width FSDP2 update."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter

import torch
import torch.distributed as dist

p = argparse.ArgumentParser()
p.add_argument('--candidate', required=True, type=Path)
p.add_argument('--output', required=True, type=Path)
a = p.parse_args()
root, output = a.candidate.resolve(), a.output.resolve()
probe = Path(os.environ['VERIFY_INFRA_ROOT']).resolve() / 'loss_normalization/fsdp_step.py'
digest = sha256(probe.read_bytes()).hexdigest()
if digest != '897d66a6dd79e2a1dc2181cda4140b83b5b6632907bf6bbf29072a02f77056b6' or not __debug__:
    raise ValueError('expected the pinned FSDP2 oracle with assertions enabled')
if torch.cuda.device_count() != 2 or not torch.version.hip:
    raise RuntimeError('expose exactly two ROCm GPUs')
os.chdir(output.parent)  # Primus writes trainer output relative to cwd.
sys.dont_write_bytecode = True
sys.path.insert(0, str(root))
fixture = runpy.run_path(str(probe))
trainer_cls = fixture['FSDP2Trainer']
binding = Path(inspect.getfile(trainer_cls.train)).resolve()
if binding != root / 'primus/backends/diffusion/trainers/base.py':
    raise ValueError(f'trainer is not bound to candidate: {binding}')
rank, world, local = fixture['setup_distributed']()
try:
    if world != 2:
        raise ValueError('expected two ranks')
    witness = output.with_name('update.log')
    with (witness if rank == 0 else Path(os.devnull)).open('w') as log, redirect_stdout(log):
        passed = fixture['check'](False, False, rank, world, local)
    verdict = torch.tensor(int(passed), device='cuda')
    dist.all_reduce(verdict, op=dist.ReduceOp.MIN)
    passed = bool(verdict.item())
    runtime = dict(torch=str(torch.__version__), hip=torch.version.hip, device=torch.cuda.get_device_name())
    baseline = output.parents[1] / '0000/result.json'
    if output.parent.name != '0000':
        baseline_metrics = json.loads(baseline.read_text())['metrics']
        if any(baseline_metrics.get(key) != value for key, value in runtime.items()):
            raise ValueError('PyTorch, HIP or GPU differs from baseline')
    metrics = dict(oracle_sha256=digest, trainer_sha256=sha256(binding.read_bytes()).hexdigest(), **runtime)
    score = None
    if passed:
        # Same four seeds, equal widths, accumulation and optimizer as the checked update.
        mean = torch.zeros(16, 2, 4)
        samples = [dict(mean=mean, logvar=torch.full_like(mean, -torch.inf), seed=i,
                        clip_encodings=torch.zeros(1), t5_encodings=torch.zeros(1, 1)) for i in range(101, 105)]
        steps = 64
        args = dict(gradient_accumulation_steps=2, shuffle=False, dataloader_num_workers=0,
                    max_grad_norm=0, max_steps=steps, learning_rate=0.02, adam_epsilon=0.1,
                    weight_decay=0, bf16=True, fsdp2_wrap_target='dit', logging_steps=steps)
        trainer = trainer_cls(fixture['FlowLoss'](torch.bfloat16), args, samples * steps, None, None, rank, world, local)
        torch.cuda.synchronize()
        dist.barrier()
        start = perf_counter()
        trainer.train()
        torch.cuda.synchronize()
        dist.barrier()
        elapsed = perf_counter() - start
        if trainer.global_step != steps:
            raise ValueError('incomplete timed training window')
        score = len(samples) * steps / elapsed
        metrics.update(steps=steps, seconds=elapsed, global_samples_per_s=score)
    if rank == 0:
        output.write_text(json.dumps(dict(status='ok', eligible=passed, score=score, metrics=metrics,
            checks=[dict(name='reduced_gradient_and_adamw_delta', passed=passed)], artifacts=[str(witness)],
            profile={'status': 'skipped'}, summary='Equal-width BF16 FSDP2 update ' + ('passed' if passed else 'mismatch'))))
finally:
    dist.destroy_process_group()
