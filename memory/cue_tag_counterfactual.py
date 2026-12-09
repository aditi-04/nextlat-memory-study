"""Evaluate cue-versus-tag counterfactuals on frozen dense-response checkpoints.

Example:
    python -m memory.cue_tag_counterfactual \
        --run-root reproduction/notebook_memory_20261115_144226/controls_6000 \
        --out results/cue_tag_counterfactual
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from baseline.device import DEVICE_CHOICES, resolve_device
from memory import task
from memory.experiment import L, build, verify_upstream


DELAYS = (4, 8, 12, 16, 24, 32, 48, 64)
PROBE_TRAIN_DELAYS = (4, 8, 16)
PRIMARY_DELAYS = (4, 8, 12, 16)
SEEDS = (1237, 1238, 1239)
GROUP_SIZE = task.GROUP
NUM_CUES = 4
CONDITIONS = {
    'gpt': 'dense_response_gpt',
    'nextlat': 'dense_response_nextlat',
}
METRICS = (
    'cue_probe_accuracy',
    'tag_probe_after_accuracy',
    'tag_probe_prequery_accuracy',
    'native_answer_accuracy',
    'binary_answer_accuracy',
    'tag_answer_sensitivity',
    'cue_flip_probability_shift',
    'cue_flip_success_rate',
)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _planned_entries(root):
    plan_path = root / 'plan.json'
    if not plan_path.is_file():
        raise FileNotFoundError(f'Missing run plan: {plan_path}')
    plan = json.loads(plan_path.read_text())
    entries = {}
    for seed in SEEDS:
        entries[seed] = {}
        for algorithm, condition in CONDITIONS.items():
            matches = [
                entry for entry in plan['entries']
                if entry['condition'] == condition
                and entry['config']['seed'] == seed
                and entry['algorithm'] == algorithm
            ]
            if len(matches) != 1:
                raise ValueError(f'Expected exactly one {condition} seed {seed} entry.')
            entry = matches[0]
            config = entry['config']
            if (config.get('num_cues') != 4
                    or config.get('loss_scope') != 'response'
                    or config.get('train_delays') != list(range(4, 17))
                    or config.get('steps') != 6000):
                raise ValueError(f'Unexpected checkpoint design for {entry["relative_run"]}.')
            entries[seed][algorithm] = entry
    return plan, entries


def _checkpoint_folders(root, entries):
    folders = {}
    for seed, pair in entries.items():
        folders[seed] = {}
        for algorithm, entry in pair.items():
            folder = root / entry['relative_run']
            for name in ('checkpoint.pt', 'config.json', 'families.json'):
                if not (folder / name).is_file():
                    raise FileNotFoundError(f'Missing {folder / name}')
            config = json.loads((folder / 'config.json').read_text())
            if config != entry['config']:
                raise ValueError(f'Run config disagrees with plan: {folder}')
            folders[seed][algorithm] = folder
    return folders


def _previous_families(folders, seed):
    result = set()
    for folder in folders[seed].values():
        manifest = json.loads((folder / 'families.json').read_text())
        for split in ('probe_train', 'test'):
            for keys in manifest.get(split, {}).values():
                result.update(keys)
    if not result:
        raise ValueError(f'No previously used families recorded for seed {seed}.')
    return result


def sample_fresh_batch(config, split, delay, examples, seed, excluded):
    """Sample complete counterfactual families, excluding earlier probe/test data."""
    if split not in ('probe_train', 'test'):
        raise ValueError('Fresh analysis data must use the probe_train or test split.')
    if examples < GROUP_SIZE or examples % GROUP_SIZE:
        raise ValueError(f'Examples must be a positive multiple of {GROUP_SIZE}.')

    generator = torch.Generator().manual_seed(seed)
    target_families = examples // GROUP_SIZE
    families, keys, seen = [], [], set(excluded)
    attempts = 0
    while len(families) < target_families:
        attempts += 1
        if attempts > 1000:
            raise RuntimeError(
                f'Could not sample {target_families} fresh families at delay {delay}; '
                'reduce --examples or use a new data seed.'
            )
        remaining = target_families - len(families)
        candidate_count = max(GROUP_SIZE, remaining * GROUP_SIZE)
        candidate, candidate_keys = task.batch(
            candidate_count, delay, generator, split, num_cues=config['num_cues']
        )
        for index, key in enumerate(candidate_keys):
            if key in seen:
                continue
            seen.add(key)
            families.append(candidate[index * GROUP_SIZE:(index + 1) * GROUP_SIZE])
            keys.append(key)
            if len(families) == target_families:
                break
    return torch.cat(families), keys


@torch.inference_mode()
def extract_activations(model, seq, fabric, batch_size):
    """Collect answer probabilities and aligned post-tag/pre-query states."""
    core = model.model.module
    parts = {'after_tag': [], 'before_query': [], 'p_blue': [], 'native_correct': [],
             'binary_correct': []}
    for chunk in seq.split(batch_size):
        prefix = chunk[:, :-2].to(fabric.device)
        with fabric.autocast():
            _, hidden = model.model(prefix, return_hidden_states=True)
            logits = core.lm_head(hidden[:, -1]).float()
        answer_logits = logits[:, [task.ANSWER_RED, task.ANSWER_BLUE]]
        p_blue = answer_logits.softmax(dim=-1)[:, 1]
        gold = chunk[:, -2].to(fabric.device)
        parts['after_tag'].append(hidden[:, NUM_CUES + 1].float().cpu().numpy())
        parts['before_query'].append(hidden[:, -2].float().cpu().numpy())
        parts['p_blue'].append(p_blue.cpu().numpy())
        parts['native_correct'].append((logits.argmax(dim=-1) == gold).cpu().numpy())
        parts['binary_correct'].append(
            ((p_blue >= 0.5) == (gold == task.ANSWER_BLUE)).cpu().numpy()
        )
    return {key: np.concatenate(values) for key, values in parts.items()}


def _fit_linear_probe(features, labels):
    probe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1500, random_state=0),
    )
    return probe.fit(features, labels)


def fit_probes(probe_data):
    """Fit on fresh probe_train families pooled across trained delays only."""
    before_query = np.concatenate([
        probe_data[delay]['activations']['before_query'] for delay in PROBE_TRAIN_DELAYS
    ])
    after_tag = np.concatenate([
        probe_data[delay]['activations']['after_tag'] for delay in PROBE_TRAIN_DELAYS
    ])
    labels = [task.labels(probe_data[delay]['seq'], num_cues=4)
              for delay in PROBE_TRAIN_DELAYS]
    bit_probes = [
        _fit_linear_probe(before_query, np.concatenate([label[f'bit_{i}'] for label in labels]))
        for i in range(4)
    ]
    nuisance = np.concatenate([label['nuisance'] for label in labels])
    return {
        'bits': bit_probes,
        'tag_after': _fit_linear_probe(after_tag, nuisance),
        'tag_before': _fit_linear_probe(before_query, nuisance),
    }


def _family_summary(values):
    values = np.asarray(values, dtype=float)
    if values.size % GROUP_SIZE:
        raise ValueError('Metric rows must preserve complete counterfactual families.')
    per_family = values.reshape(-1, GROUP_SIZE).mean(axis=1)
    return _family_values_summary(per_family)


def _family_values_summary(per_family):
    per_family = np.asarray(per_family, dtype=float).reshape(-1)
    if not len(per_family):
        raise ValueError('At least one family is required to summarize a metric.')
    se = (float(per_family.std(ddof=1) / np.sqrt(len(per_family)))
          if len(per_family) > 1 else 0.0)
    return {'mean': float(per_family.mean()), 'family_se': se,
            'families': int(len(per_family))}


def score_probes(probes, seq, activations):
    labels = task.labels(seq, num_cues=4)
    bit_correct = np.column_stack([
        probe.predict(activations['before_query']) == labels[f'bit_{i}']
        for i, probe in enumerate(probes['bits'])
    ])
    return {
        'cue_probe_accuracy': _family_summary(bit_correct.mean(axis=1)),
        'tag_probe_after_accuracy': _family_summary(
            probes['tag_after'].predict(activations['after_tag']) == labels['nuisance']
        ),
        'tag_probe_prequery_accuracy': _family_summary(
            probes['tag_before'].predict(activations['before_query']) == labels['nuisance']
        ),
    }


def score_counterfactuals(seq, activations):
    """Score paired cue flips and all pairwise swaps of the four nuisance tags."""
    if len(seq) % GROUP_SIZE:
        raise ValueError('Counterfactual data must contain whole families.')
    labels = task.labels(seq, num_cues=4)
    p_blue = activations['p_blue']
    native_correct = activations['native_correct']
    binary_correct = activations['binary_correct']
    tag_effects, cue_shifts, cue_success = [], [], []

    for start in range(0, len(seq), GROUP_SIZE):
        stop = start + GROUP_SIZE
        probabilities = np.full((2, task.TAGS), np.nan)
        for row in range(start, stop):
            cue = int(labels['cue'][row])
            tag = int(labels['nuisance'][row])
            if not np.isnan(probabilities[cue, tag]):
                raise ValueError('Duplicate cue/tag condition within a family.')
            probabilities[cue, tag] = p_blue[row]
        if np.isnan(probabilities).any():
            raise ValueError('Incomplete cue/tag counterfactual family.')

        tag_differences = []
        for cue in range(2):
            values = probabilities[cue]
            tag_differences.extend(
                abs(values[left] - values[right])
                for left in range(task.TAGS)
                for right in range(left + 1, task.TAGS)
            )
        tag_effects.append(float(np.mean(tag_differences)))

        shifts = probabilities[1] - probabilities[0]
        cue_shifts.append(float(shifts.mean()))
        cue_success.append(float(np.mean((probabilities[0] < 0.5)
                                         & (probabilities[1] >= 0.5))))

    return {
        'native_answer_accuracy': _family_summary(native_correct),
        'binary_answer_accuracy': _family_summary(binary_correct),
        'tag_answer_sensitivity': _family_values_summary(tag_effects),
        'cue_flip_probability_shift': _family_values_summary(cue_shifts),
        'cue_flip_success_rate': _family_values_summary(cue_success),
    }


def _summary(values):
    values = np.asarray(values, dtype=float)
    return {
        'mean': float(values.mean()),
        'sd_across_seeds': float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        'seed_values': values.tolist(),
    }


def aggregate(records):
    per_delay, primary = {}, {}
    algorithms = ('gpt', 'nextlat')
    for algorithm in algorithms:
        per_delay[algorithm] = {}
        for delay in DELAYS:
            matching = [r for r in records
                        if r['algorithm'] == algorithm and r['delay'] == delay]
            per_delay[algorithm][str(delay)] = {
                metric: _summary([r['metrics'][metric]['mean'] for r in matching])
                for metric in METRICS
            }

    for metric in METRICS:
        seed_values = {}
        for algorithm in algorithms:
            seed_values[algorithm] = []
            for seed in SEEDS:
                values = [
                    record['metrics'][metric]['mean'] for record in records
                    if record['algorithm'] == algorithm
                    and record['seed'] == seed
                    and record['delay'] in PRIMARY_DELAYS
                ]
                if len(values) != len(PRIMARY_DELAYS):
                    raise ValueError(f'Missing primary-delay records for {algorithm}, seed {seed}.')
                seed_values[algorithm].append(float(np.mean(values)))
        differences = np.asarray(seed_values['nextlat']) - np.asarray(seed_values['gpt'])
        primary[metric] = {
            'NTP': _summary(seed_values['gpt']),
            'NextLat': _summary(seed_values['nextlat']),
            'NextLat_minus_NTP': _summary(differences),
        }
    return {'primary_delays': list(PRIMARY_DELAYS),
            'all_delays': list(DELAYS), 'per_delay': per_delay, 'primary': primary}


def _write_outputs(out, protocol, records, datasets):
    out.mkdir(parents=True, exist_ok=True)
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    np.savez_compressed(
        out / 'fresh_evaluation_data.npz',
        **{
            f'seed{seed}/{split}/delay{delay}': part['seq'].numpy()
            for seed, splits in datasets.items()
            for split, delays in splits.items()
            for delay, part in delays.items()
        },
    )
    family_manifest = {
        str(seed): {
            split: {
                str(delay): part['families'] for delay, part in delays.items()
            }
            for split, delays in splits.items()
        }
        for seed, splits in datasets.items()
    }
    (out / 'fresh_families.json').write_text(json.dumps(family_manifest, indent=2) + '\n')

    fields = ['seed', 'algorithm', 'model', 'delay', 'checkpoint_sha256']
    fields.extend(name for metric in METRICS for name in
                  (metric, f'{metric}_family_se', f'{metric}_families'))
    with (out / 'per_seed.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {key: record[key] for key in
                   ('seed', 'algorithm', 'model', 'delay', 'checkpoint_sha256')}
            for metric in METRICS:
                row[metric] = record['metrics'][metric]['mean']
                row[f'{metric}_family_se'] = record['metrics'][metric]['family_se']
                row[f'{metric}_families'] = record['metrics'][metric]['families']
            writer.writerow(row)

    summary = aggregate(records)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'results.json').write_text(json.dumps(records, indent=2) + '\n')
    _plot(summary, out / 'cue_tag_results.png')
    _write_report(summary, protocol, out / 'REPORT.md')
    return summary


def _plot(summary, path):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.alpha': 0.2,
    })
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    styles = {'gpt': ('#245B80', 'NTP'), 'nextlat': ('#A64E24', 'NextLat')}
    panels = [
        ('cue_probe_accuracy', 'Pre-query cue-bit probe', 'Accuracy (%)', 50),
        ('tag_probe_prequery_accuracy', 'Pre-query nuisance-tag probe', 'Accuracy (%)', 25),
        ('tag_answer_sensitivity', 'Answer sensitivity to tag swaps', 'Mean |Δ P(BLUE)|', None),
        ('cue_flip_probability_shift', 'Answer response to cue flip', 'Mean Δ P(BLUE), cue 0→1', 0),
    ]
    for ax, (metric, title, ylabel, baseline) in zip(axes.flat, panels):
        for algorithm, (color, label) in styles.items():
            values = [summary['per_delay'][algorithm][str(delay)][metric] for delay in DELAYS]
            means = np.asarray([value['mean'] for value in values]) * 100
            errors = np.asarray([value['sd_across_seeds'] for value in values]) * 100
            ax.errorbar(DELAYS, means, yerr=errors, marker='o', capsize=3,
                        color=color, label=label)
        ax.axvspan(4, 16, color='grey', alpha=0.08)
        if baseline is not None:
            ax.axhline(baseline, color='grey', linestyle=':', linewidth=1)
        ax.set(title=title, xlabel='Distractor delay', ylabel=ylabel, xticks=DELAYS)
    axes[0, 0].legend(frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_report(summary, protocol, path):
    primary = summary['primary']
    metrics = [
        ('cue_probe_accuracy', 'Pre-query cue-bit probe accuracy'),
        ('tag_probe_after_accuracy', 'Tag probe accuracy immediately after tag'),
        ('tag_probe_prequery_accuracy', 'Pre-query tag probe accuracy'),
        ('tag_answer_sensitivity', 'Answer sensitivity to tag swaps (lower is less sensitive)'),
        ('cue_flip_probability_shift', 'Signed answer-probability shift after cue flip'),
        ('cue_flip_success_rate', 'Correct answer-flip rate'),
        ('native_answer_accuracy', 'Unrestricted native answer accuracy'),
    ]
    lines = [
        '# Matched cue-versus-tag counterfactual test',
        '',
        'Frozen dense-delay, response-only checkpoints; no backbone retraining.',
        f'Fresh examples per delay and seed: {protocol["test_examples_per_delay"]} test and '
        f'{protocol["probe_examples_per_delay"]} probe-training sequences.',
        'Probe training uses only fresh families at delays 4, 8, and 16. The primary '
        'summary averages test delays 4, 8, 12, and 16; longer delays are reported '
        'separately because they also involve positional extrapolation.',
        '',
        '| Measure (primary delays) | NTP mean ± seed SD | NextLat mean ± seed SD | '
        'NextLat − NTP mean ± seed SD |',
        '|---|---:|---:|---:|',
    ]
    for metric, label in metrics:
        values = primary[metric]
        def fmt(stat):
            return f'{100 * stat["mean"]:.2f} ± {100 * stat["sd_across_seeds"]:.2f}%'
        lines.append(
            f'| {label} | {fmt(values["NTP"])} | {fmt(values["NextLat"])} | '
            f'{fmt(values["NextLat_minus_NTP"])} |'
        )
    lines.extend([
        '',
        'Cue and tag probe chance levels are 50% and 25%, respectively. Tag-answer '
        'sensitivity is the mean absolute change in the binary answer distribution '
        'across all pairwise swaps of the four nuisance-tag values. Cue-flip probability '
        'shift is signed so a positive value means P(BLUE) rises when the queried cue '
        'changes from 0 to 1. Answer probabilities are normalized over the two answer '
        'tokens; native accuracy uses the unrestricted vocabulary argmax.',
        '',
        'Uncertainty in the primary table is sample SD across the three matched training '
        'seeds. Per-family standard errors and all eight delays are in `per_seed.csv` '
        'and `summary.json`. Probe decoding measures linear accessibility, not proof '
        'that information is absent from a representation.',
        '',
        'Fresh data are stored in `fresh_evaluation_data.npz`; family hashes are in '
        '`fresh_families.json`, and the exact protocol is in `protocol.json`.',
    ])
    path.write_text('\n'.join(lines) + '\n')


def run(run_root, out, test_examples=1024, probe_examples=1024,
        batch_size=32, data_seed=6120626, device='cpu'):
    run_root, out = Path(run_root), Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {out}')
    if test_examples % GROUP_SIZE or probe_examples % GROUP_SIZE:
        raise ValueError(f'Example counts must be multiples of {GROUP_SIZE}.')
    if batch_size < 1:
        raise ValueError('batch_size must be positive.')

    verify_upstream()
    plan, entries = _planned_entries(run_root)
    folders = _checkpoint_folders(run_root, entries)
    torch.set_num_threads(2)
    data = {}
    for seed in SEEDS:
        excluded = _previous_families(folders, seed)
        data[seed] = {'probe_train': {}, 'test': {}}
        used_new = set()
        split_specs = (
            ('probe_train', PROBE_TRAIN_DELAYS, probe_examples, 1000003),
            ('test', DELAYS, test_examples, 2000003),
        )
        for split, delays, count, split_offset in split_specs:
            for delay in delays:
                sample_seed = data_seed + seed * 1009 + delay * 9176 + split_offset
                seq, keys = sample_fresh_batch(
                    entries[seed]['gpt']['config'], split, delay, count,
                    sample_seed, excluded | used_new,
                )
                if set(keys) & excluded or set(keys) & used_new:
                    raise AssertionError('Fresh family overlaps a previous or new split.')
                used_new.update(keys)
                data[seed][split][delay] = {'seq': seq, 'families': keys}

    records = []
    checkpoint_hashes = {}
    with threadpool_limits(limits=2):
        for seed in SEEDS:
            for algorithm in ('gpt', 'nextlat'):
                entry = entries[seed][algorithm]
                folder = folders[seed][algorithm]
                config = entry['config']
                checkpoint_path = folder / 'checkpoint.pt'
                checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
                if (checkpoint.get('step') != config['steps']
                        or checkpoint.get('config') != config
                        or checkpoint.get('algorithm') != algorithm):
                    raise ValueError(f'Checkpoint metadata mismatch: {checkpoint_path}')
                checkpoint_hash = _sha256(checkpoint_path)
                checkpoint_hashes[f'{algorithm}/seed{seed}'] = checkpoint_hash

                fabric = L.Fabric(accelerator=device, devices=1, precision=config['precision'])
                fabric.launch()
                model = build(config, algorithm, fabric)
                model.model.module.load_state_dict(checkpoint['model'])
                model.eval()
                for parameter in model.model.parameters():
                    parameter.requires_grad_(False)

                probe_data = {}
                for delay in PROBE_TRAIN_DELAYS:
                    part = data[seed]['probe_train'][delay]
                    part['activations'] = extract_activations(
                        model, part['seq'], fabric, batch_size
                    )
                    probe_data[delay] = part
                probes = fit_probes(probe_data)

                for delay in DELAYS:
                    part = data[seed]['test'][delay]
                    activations = extract_activations(model, part['seq'], fabric, batch_size)
                    metrics = score_probes(probes, part['seq'], activations)
                    metrics.update(score_counterfactuals(part['seq'], activations))
                    records.append({
                        'seed': seed,
                        'algorithm': algorithm,
                        'model': 'NTP' if algorithm == 'gpt' else 'NextLat',
                        'delay': delay,
                        'checkpoint_sha256': checkpoint_hash,
                        'metrics': metrics,
                    })
                    print(
                        f'{algorithm} seed{seed} delay{delay}: '
                        f'cue_probe={metrics["cue_probe_accuracy"]["mean"]:.3f}, '
                        f'tag_sensitivity={metrics["tag_answer_sensitivity"]["mean"]:.3f}, '
                        f'cue_shift={metrics["cue_flip_probability_shift"]["mean"]:.3f}',
                        flush=True,
                    )

    old_family_counts = {
        str(seed): len(_previous_families(folders, seed)) for seed in SEEDS
    }
    protocol = {
        'source_run_root': str(run_root.resolve()),
        'source_plan_sha256': _sha256(run_root / 'plan.json'),
        'analysis_source_sha256': _sha256(Path(__file__)),
        'seeds': list(SEEDS),
        'models': {'gpt': 'NTP', 'nextlat': 'NextLat'},
        'condition': 'dense-delay, response-only, 6000-step matched checkpoints',
        'test_delays': list(DELAYS),
        'probe_training_delays': list(PROBE_TRAIN_DELAYS),
        'primary_delays': list(PRIMARY_DELAYS),
        'test_examples_per_delay': test_examples,
        'probe_examples_per_delay': probe_examples,
        'batch_size': batch_size,
        'fresh_data_seed': data_seed,
        'data_split': 'Family-hash test/probe_train split; generated family hashes excluded from prior checkpoint manifests.',
        'excluded_prior_families_by_seed': old_family_counts,
        'checkpoint_sha256': checkpoint_hashes,
        'state_sites': {
            'after_tag': 'Final normalized hidden state at token index 5 (BOS + four cues + tag).',
            'before_query': 'Final normalized hidden state at the last distractor token.',
        },
        'probe': 'StandardScaler + LogisticRegression(C=1), trained on fresh probe_train families pooled over delays 4,8,16.',
        'tag_sensitivity': 'Mean absolute P(BLUE) difference over every pair of four nuisance-tag values, averaged over both queried-cue values.',
        'cue_flip': 'Signed P(BLUE) change for queried cue 0 -> 1, paired by family and nuisance tag.',
        'answer_probabilities': 'Softmax over ANSWER_RED and ANSWER_BLUE logits only; unrestricted native accuracy is reported separately.',
        'uncertainty': 'Per-family SE within each seed; sample SD across the three matched seeds in aggregate.',
        'backbone_training': False,
    }
    summary = _write_outputs(out, protocol, records, data)
    print(f'Wrote cue/tag counterfactual results to {out}', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True,
                        help='Run directory containing plan.json and the six dense-response checkpoints.')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--test-examples', type=int, default=1024,
                        help='Counterfactual sequences per delay and seed; must be divisible by eight.')
    parser.add_argument('--probe-examples', type=int, default=1024,
                        help='Fresh probe-training sequences per trained delay and seed; divisible by eight.')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--data-seed', type=int, default=6120626)
    parser.add_argument('--device', choices=DEVICE_CHOICES, default='cpu')
    args = parser.parse_args()
    resolved_device = resolve_device(args.device)
    run(args.run_root, args.out, args.test_examples, args.probe_examples,
        args.batch_size, args.data_seed, resolved_device)


if __name__ == '__main__':
    main()
