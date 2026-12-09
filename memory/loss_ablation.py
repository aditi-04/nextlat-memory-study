"""Matched NTP, MSE-only, KL-only, and combined NextLat loss ablation.

Plan without training:
    python -m memory.loss_ablation --out runs/loss_ablation --plan-only
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from memory.experiment import ROOT, validate, verify_upstream
from memory.sweep import subprocess_entry
from baseline.device import DEVICE_CHOICES, default_precision, resolve_device


SOURCES = ['baseline/device.py', 'baseline/run_pathstar.py', 'memory/experiment.py', 'memory/task.py',
           'memory/analysis.py', 'memory/loss_ablation.py']


def make_plan(steps=6000, seeds=(1237, 1238, 1239), examples=1024,
              precision='32-true'):
    base = json.loads((ROOT / 'memory/configs/pilot.json').read_text())
    base.update(
        num_cues=4, steps=steps, eval_every=500, eval_examples=examples,
        probe_examples_per_delay=examples, train_delays=list(range(4, 17)),
        eval_delays=[4, 8, 12, 16, 24, 32, 48, 64],
        validation_delays=[4, 8, 16], probe_delays=[4, 8, 16],
        loss_scope='response', precision=precision,
        scope='matched independent NextLat auxiliary-loss ablation',
    )
    conditions = [
        ('ntp', 'gpt', 0., 0.),
        ('mse_only', 'nextlat', 1., 0.),
        ('kl_only', 'nextlat', 0., 1.),
        ('mse_kl', 'nextlat', 1., 1.),
    ]
    entries = []
    for condition, algorithm, lambda_mse, lambda_kl in conditions:
        for seed in seeds:
            config = dict(base, seed=seed, lambda_aux=1.,
                          lambda_mse=lambda_mse, lambda_kl=lambda_kl)
            if algorithm == 'gpt':
                config['lambda_aux'] = 0.
            validate(config)
            entries.append(dict(
                condition=condition, algorithm=algorithm,
                relative_run=f'{condition}/seed{seed}/{algorithm}', config=config,
            ))
    if len(set(seeds)) != len(seeds):
        raise ValueError('Seeds must be unique.')
    return dict(
        version=1, seeds=list(seeds),
        factors={'lambda_mse': [0., 1.], 'lambda_kl': [0., 1.]},
        conditions=[name for name, *_ in conditions],
        matched_data_rule='Each condition with a seed uses the same deterministic train/validation/test streams.',
        checkpoint_rule='Fixed final-budget checkpoint; no test-based checkpoint selection.',
        source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                       for name in SOURCES},
        entries=entries,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1237, 1238, 1239])
    parser.add_argument('--examples', type=int, default=1024)
    parser.add_argument('--device', choices=DEVICE_CHOICES, default='auto')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    verify_upstream()
    device = resolve_device(args.device)
    if args.workers < 1 or (device in ('cuda', 'mps') and args.workers != 1):
        raise ValueError('Use positive CPU workers; accelerator runs require one worker.')
    plan = make_plan(args.steps, args.seeds, args.examples,
                     default_precision(device))
    args.out.mkdir(parents=True, exist_ok=True)
    plan_path = args.out / 'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError('This output directory already has a different immutable plan.')
    plan_path.write_text(json.dumps(plan, indent=2) + '\n')
    (args.out / 'plan.sha256').write_text(hashlib.sha256(plan_path.read_bytes()).hexdigest() + '\n')
    print(f'Loss-ablation plan: {len(plan["entries"])} runs; {args.steps} steps.', flush=True)
    if args.plan_only:
        return
    if args.workers == 1:
        for entry in plan['entries']:
            print(f'RUN {entry["relative_run"]}', flush=True)
            subprocess_entry(entry, args.out, device)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(subprocess_entry, entry, args.out, device)
                       for entry in plan['entries']]
            for future in as_completed(futures):
                print(f'COMPLETED {future.result()}', flush=True)


if __name__ == '__main__':
    main()
