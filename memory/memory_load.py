"""Sweep cue count and trained delay range with explicit learning gates.

Plan without training:
    python -m memory.memory_load --out runs/memory_load --plan-only
"""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from memory.experiment import ROOT, validate, verify_upstream
from memory.sweep import subprocess_entry
from baseline.device import DEVICE_CHOICES, default_precision, resolve_device


SOURCES = ['baseline/device.py', 'baseline/run_pathstar.py', 'memory/experiment.py', 'memory/task.py',
           'memory/analysis.py', 'memory/memory_load.py']


def make_plan(steps=6000, seeds=(1237, 1238, 1239), examples=1024,
              cue_counts=(4, 8, 16), precision='32-true'):
    base = json.loads((ROOT / 'memory/configs/pilot.json').read_text())
    train_delays = [4, 8, 16, 32, 64]
    base.update(
        steps=steps, eval_every=500, eval_examples=examples,
        probe_examples_per_delay=examples, train_delays=train_delays,
        eval_delays=[4, 8, 16, 32, 64, 96, 128],
        validation_delays=train_delays, probe_delays=[4, 16, 64],
        loss_scope='response', precision=precision,
        scope='memory-load study varying cue count and training/evaluation delay',
    )
    entries = []
    for num_cues in cue_counts:
        for algorithm in ['gpt', 'nextlat']:
            for seed in seeds:
                config = dict(base, seed=seed, num_cues=num_cues,
                              lambda_aux=0. if algorithm == 'gpt' else 1.)
                validate(config)
                entries.append(dict(
                    condition=f'cues{num_cues}_{algorithm}', algorithm=algorithm,
                    relative_run=f'cues{num_cues}_{algorithm}/seed{seed}/{algorithm}',
                    config=config,
                ))
    if len(set(seeds)) != len(seeds) or len(set(cue_counts)) != len(cue_counts):
        raise ValueError('Seeds and cue counts must each be unique.')
    return dict(
        version=1, seeds=list(seeds), cue_counts=list(cue_counts),
        train_delays=train_delays, evaluation_delays=base['eval_delays'],
        in_distribution_gate=0.95,
        gate_rule='Final validation answer accuracy must be at least 95% at every trained delay; test scores are not used for gating.',
        decision_rule='Report every run; interpret out-of-range retention separately from gate results.',
        checkpoint_rule='Fixed final-budget checkpoint; no test-based checkpoint selection.',
        source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                       for name in SOURCES},
        entries=entries,
    )


def write_summary(root, plan):
    rows = []
    for entry in plan['entries']:
        result_path = root / entry['relative_run'] / 'results.json'
        if not result_path.exists():
            raise FileNotFoundError(f'Missing completed run: {result_path}')
        result = json.loads(result_path.read_text())
        delay_results = result['test']
        validation_path = result_path.parent / 'validation.jsonl'
        if not validation_path.exists():
            raise FileNotFoundError(f'Missing validation history: {validation_path}')
        validation_rows = [
            json.loads(line) for line in validation_path.read_text().splitlines() if line.strip()
        ]
        if not validation_rows:
            raise ValueError(f'No validation results in {validation_path}')
        final_validation = validation_rows[-1]['delays']
        gate = all(
            final_validation[str(delay)]['answer_accuracy'] >= plan['in_distribution_gate']
            for delay in plan['train_delays']
        )
        for delay, values in delay_results.items():
            rows.append(dict(
                seed=result['seed'], num_cues=result['num_cues'],
                algorithm=entry['algorithm'], delay=int(delay),
                answer_accuracy=values['answer_accuracy'],
                in_training_delays=values['in_training_delays'],
                in_distribution_gate_passed=gate,
            ))
    path = root / 'memory_load_per_seed.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1237, 1238, 1239])
    parser.add_argument('--examples', type=int, default=1024)
    parser.add_argument('--cue-counts', type=int, nargs='+', default=[4, 8, 16])
    parser.add_argument('--device', choices=DEVICE_CHOICES, default='auto')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    verify_upstream()
    device = resolve_device(args.device)
    if args.workers < 1 or (device in ('cuda', 'mps') and args.workers != 1):
        raise ValueError('Use positive CPU workers; accelerator runs require one worker.')
    plan = make_plan(args.steps, args.seeds, args.examples, args.cue_counts,
                     default_precision(device))
    args.out.mkdir(parents=True, exist_ok=True)
    plan_path = args.out / 'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError('This output directory already has a different immutable plan.')
    plan_path.write_text(json.dumps(plan, indent=2) + '\n')
    (args.out / 'plan.sha256').write_text(hashlib.sha256(plan_path.read_bytes()).hexdigest() + '\n')
    print(f'Memory-load plan: {len(plan["entries"])} runs; {args.steps} steps.', flush=True)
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
    write_summary(args.out, plan)


if __name__ == '__main__':
    main()
