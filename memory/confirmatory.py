"""Fresh-seed confirmatory evaluation of dense, response-supervised recall.

Plan without training:
    python -m memory.confirmatory --out runs/confirmatory --plan-only
"""
import argparse
import csv
import hashlib
import json
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from memory.experiment import ROOT, validate, verify_upstream
from memory.sweep import subprocess_entry
from baseline.device import DEVICE_CHOICES, default_precision, resolve_device


OLD_SEEDS = {1234, 1235, 1236, 1237, 1238, 1239}
SOURCES = ['baseline/device.py', 'baseline/run_pathstar.py', 'memory/experiment.py', 'memory/task.py',
           'memory/analysis.py', 'memory/confirmatory.py']


def make_plan(steps=6000, seeds=(1240, 1241, 1242, 1243, 1244), examples=1024,
              precision='32-true'):
    base = json.loads((ROOT / 'memory/configs/pilot.json').read_text())
    base.update(
        num_cues=4, steps=steps, eval_every=500, eval_examples=examples,
        probe_examples_per_delay=examples, train_delays=list(range(4, 17)),
        eval_delays=[4, 8, 12, 16, 24, 32, 48, 64],
        validation_delays=[4, 8, 16], probe_delays=[4, 8, 16],
        loss_scope='response', precision=precision,
        scope='confirmatory dense/response evaluation on fresh seeds and held-out noise families',
    )
    entries = []
    for seed in seeds:
        for algorithm in ['gpt', 'nextlat']:
            config = dict(base, seed=seed, lambda_aux=0. if algorithm == 'gpt' else 1.)
            validate(config)
            entries.append(dict(
                condition=f'dense_response_{algorithm}',
                algorithm=algorithm,
                relative_run=f'dense_response_{algorithm}/seed{seed}/{algorithm}',
                config=config,
            ))
    if len(set(seeds)) != len(seeds) or OLD_SEEDS.intersection(seeds):
        raise ValueError('Confirmatory seeds must be unique and unused by the exploratory study.')
    if len(seeds) < 3:
        raise ValueError('Use at least three fresh seeds for the confirmatory study.')
    return dict(
        version=1, seeds=list(seeds), primary_metric='native answer accuracy at delay 64',
        primary_delay=64, test_split='hash-separated test noise families; generated from fresh seeds',
        checkpoint_rule='Fixed final-budget checkpoint; no test-based checkpoint selection.',
        decision_rule='Report all seeds; calculate matched NextLat-minus-NTP differences at delay 64.',
        source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                       for name in SOURCES},
        entries=entries,
    )


def write_summary(root, entries):
    rows = []
    for entry in entries:
        result_path = root / entry['relative_run'] / 'results.json'
        if not result_path.exists():
            raise FileNotFoundError(f'Missing completed run: {result_path}')
        result = json.loads(result_path.read_text())
        for delay, values in result['test'].items():
            probes = values.get('probes', {})
            cue_probe = probes.get('before_query/stored_bits_mean', {})
            rows.append(dict(
                seed=result['seed'], algorithm=entry['algorithm'], delay=int(delay),
                answer_accuracy=values['answer_accuracy'],
                stored_cue_probe_accuracy=cue_probe.get('accuracy'),
                in_training_delays=values['in_training_delays'],
            ))
    path = root / 'confirmatory_per_seed.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    by_seed = {}
    for row in rows:
        if row['delay'] == 64:
            by_seed.setdefault(row['seed'], {})[row['algorithm']] = row['answer_accuracy']
    if any(set(pair) != {'gpt', 'nextlat'} for pair in by_seed.values()):
        raise ValueError('Delay-64 summary requires both matched models for every seed.')
    differences = [pair['nextlat'] - pair['gpt'] for pair in by_seed.values()]
    model_scores = {
        algorithm: [pair[algorithm] for pair in by_seed.values()]
        for algorithm in ['gpt', 'nextlat']
    }
    summary = dict(
        primary_delay=64, seeds=sorted(by_seed),
        per_algorithm={
            algorithm: dict(mean=statistics.mean(scores),
                            sample_sd=statistics.stdev(scores) if len(scores) > 1 else None)
            for algorithm, scores in model_scores.items()
        },
        matched_nextlat_minus_ntp=dict(
            per_seed=differences, mean=statistics.mean(differences),
            sample_sd=statistics.stdev(differences) if len(differences) > 1 else None,
        ),
    )
    (root / 'confirmatory_primary.json').write_text(json.dumps(summary, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1240, 1241, 1242, 1243, 1244])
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
    print(f'Confirmatory plan: {len(plan["entries"])} runs; {args.steps} steps.', flush=True)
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
    write_summary(args.out, plan['entries'])


if __name__ == '__main__':
    main()
