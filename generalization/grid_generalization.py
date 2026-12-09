"""Held-out grid-state combination generalization experiment.

Plan without training:
    python -m generalization.grid_generalization --out runs/generalization --plan-only
"""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

from baseline.device import DEVICE_CHOICES, default_precision, resolve_device
import torch

from memory.experiment import ROOT, verify_upstream
from memory.followup_utils import (
    base_config, run_one, write_per_seed_csv, write_plan,
)
BOS = 0
START0 = 8
GOAL0 = 24
NOISE0 = 40
NOISE_COUNT = 16
QUERY = 56
ACTION0 = 57
EOS = 63
VOCAB_SIZE = 64
SPLITS = {
    'train': range(14),
    'probe_train': range(14, 16),
    'validation': range(16, 18),
    'test': range(18, 20),
}
SOURCES = ['baseline/device.py', 'baseline/run_pathstar.py', 'memory/experiment.py', 'memory/task.py',
           'memory/followup_utils.py',
           'generalization/grid_generalization.py']


def pair_bucket(start, goal, grid_size):
    pair = f'{grid_size}:{start}:{goal}'.encode()
    return int.from_bytes(hashlib.sha256(pair).digest()[:8], 'big') % 20


def optimal_action(start, goal, grid_size):
    start_row, start_col = divmod(start, grid_size)
    goal_row, goal_col = divmod(goal, grid_size)
    if start_row > goal_row:
        return 0  # north
    if start_row < goal_row:
        return 2  # south
    if start_col > goal_col:
        return 3  # west
    if start_col < goal_col:
        return 1  # east
    return 4  # stay


def sample_batch(n, delay, generator, split, seed, grid_size=4):
    if n < 1 or delay < 4:
        raise ValueError('Use at least one example and a delay >= 4.')
    if grid_size < 2:
        raise ValueError('Grid size must be at least 2.')

    state_count = grid_size * grid_size
    allowed = SPLITS[split]
    rows, families, seen = [], [], set()
    attempts = 0
    while len(rows) < n:
        attempts += 1
        if attempts > n * 1000:
            raise RuntimeError('Could not generate enough held-out grid combinations.')
        start = int(torch.randint(state_count, (), generator=generator))
        goal = int(torch.randint(state_count, (), generator=generator))
        if pair_bucket(start, goal, grid_size) not in allowed:
            continue
        noise = torch.randint(NOISE0, NOISE0 + NOISE_COUNT,
                              (delay,), generator=generator).tolist()
        sequence = [BOS, START0 + start, GOAL0 + goal,
                    *noise, QUERY, ACTION0 + optimal_action(start, goal, grid_size), EOS]
        key = hashlib.sha256(bytes(sequence)).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        families.append(f'{grid_size}:{start}:{goal}')
        rows.append(sequence)
    return torch.tensor(rows, dtype=torch.long), families, {}


def make_plan(steps=2000, seeds=(1601, 1602, 1603), examples=1024,
              grid_size=4, precision='32-true'):
    train_delays = [4, 8, 16]
    eval_delays = [4, 8, 16, 24, 32, 48, 64]
    entries = []
    for algorithm in ['gpt', 'nextlat']:
        for seed in seeds:
            config = base_config(
                seed, VOCAB_SIZE, max(eval_delays) + 7,
                train_delays, eval_delays, steps, examples,
            )
            config.update(
                precision=precision,
                lambda_aux=0. if algorithm == 'gpt' else 1.,
                lambda_mse=0. if algorithm == 'gpt' else 1.,
                lambda_kl=0. if algorithm == 'gpt' else 1.,
                grid_size=grid_size,
                scope='held-out start/goal pair generalization on a small grid',
            )
            entries.append(dict(
                condition=f'grid{grid_size}_{algorithm}',
                algorithm=algorithm,
                relative_run=f'grid{grid_size}_{algorithm}/seed{seed}/{algorithm}',
                config=config,
            ))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Provide a nonempty list of unique seeds.')
    if grid_size < 2:
        raise ValueError('Grid size must be at least 2.')
    return dict(
        version=1,
        seeds=list(seeds),
        grid_size=grid_size,
        task='Given a start state and goal state on a square grid, predict the shortest-policy next action.',
        generalization_split='Hash-separated held-out start/goal pairs; probe and test pairs are not seen during training.',
        answer_actions=['north', 'east', 'south', 'west', 'stay'],
        controls={
            'train_delays': train_delays,
            'eval_delays': eval_delays,
            'loss_scope': 'response',
            'fixed_budget_steps': steps,
        },
        source_sha256={
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in SOURCES
        },
        entries=entries,
    )


def write_summary(out, records):
    rows = []
    for record in records:
        for delay, metrics in record['result']['test'].items():
            rows.append({
                'condition': record['condition'],
                'algorithm': record['algorithm'],
                'seed': record['result']['seed'],
                'delay': int(delay),
                'heldout_pair_accuracy': metrics['answer_accuracy'],
                'in_training_delays': metrics['in_training_delays'],
                'probes': json.dumps(metrics['probes'], sort_keys=True),
            })
    if not rows:
        raise ValueError('Cannot write a generalization summary without completed runs.')

    csv_path = out / 'generalization_per_seed.csv'
    with csv_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    primary = [
        row for row in rows
        if row['delay'] == 64
    ]
    paired = {}
    for row in primary:
        paired.setdefault(row['seed'], {})[row['algorithm']] = row['heldout_pair_accuracy']
    if any(set(scores) != {'gpt', 'nextlat'} for scores in paired.values()):
        raise ValueError('Delay-64 summary requires both matched models for every seed.')
    differences = [scores['nextlat'] - scores['gpt'] for scores in paired.values()]
    summary = {}
    for algorithm in ['gpt', 'nextlat']:
        values = [scores[algorithm] for scores in paired.values()]
        summary[algorithm] = {
            'mean': statistics.mean(values),
            'sample_sd': statistics.stdev(values) if len(values) > 1 else None,
        }
    summary['matched_nextlat_minus_ntp'] = {
        'per_seed': differences,
        'mean': statistics.mean(differences),
        'sample_sd': statistics.stdev(differences) if len(differences) > 1 else None,
    }
    (out / 'generalization_primary.json').write_text(json.dumps(summary, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1601, 1602, 1603])
    parser.add_argument('--examples', type=int, default=1024)
    parser.add_argument('--grid-size', type=int, default=4)
    parser.add_argument('--device', choices=DEVICE_CHOICES, default='auto')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    verify_upstream()
    device = resolve_device(args.device)
    precision = default_precision(device)
    plan = make_plan(args.steps, args.seeds, args.examples, args.grid_size, precision)
    write_plan(args.out, plan)
    if args.plan_only:
        print(f'Generalization plan: {len(plan["entries"])} runs; no training launched.',
              flush=True)
        return
    print(f'Generalization plan: {len(plan["entries"])} runs.', flush=True)

    records = []
    for entry in plan['entries']:
        grid_size = entry['config']['grid_size']
        sample = lambda n, delay, generator, split, seed: sample_batch(
            n, delay, generator, split, seed, grid_size)
        result = run_one(
            entry['config'], entry['algorithm'], sample,
            args.out / entry['relative_run'], device,
        )
        records.append({
            'condition': entry['condition'],
            'algorithm': entry['algorithm'],
            'result': result,
        })
    write_summary(args.out, records)
    write_per_seed_csv(
        args.out / 'generalization_rows.csv',
        records,
        'heldout_grid_pairs',
    )


if __name__ == '__main__':
    main()
