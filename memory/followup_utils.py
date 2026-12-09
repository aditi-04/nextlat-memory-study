"""Shared fixed-budget training and layer-probe helpers for follow-up tasks."""
import csv
import json
from pathlib import Path

from baseline.run_pathstar import L
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from memory.experiment import ROOT, backward_batch, build, loss_context, validate


def base_config(seed, vocab_size, block_size, train_delays, eval_delays, steps,
                examples, lambda_mse=1., lambda_kl=1.):
    config = json.loads((ROOT / 'memory/configs/pilot.json').read_text())
    config.update(
        seed=seed, steps=steps, eval_every=steps, eval_examples=examples,
        probe_examples_per_delay=examples, train_delays=list(train_delays),
        eval_delays=list(eval_delays), validation_delays=list(train_delays),
        probe_delays=list(train_delays), loss_scope='response',
        vocab_size=vocab_size, block_size=block_size,
        lambda_aux=1., lambda_mse=lambda_mse, lambda_kl=lambda_kl,
        scope='synthetic follow-up prototype; see plan for task definition',
    )
    validate(config)
    return config


def hidden_features(model, sequence):
    """Return final-position states from every residual block and final norm."""
    core = model.model.module
    captured = {}
    handles = []
    for index, block in enumerate(core.transformer.blocks):
        def save_output(_module, _inputs, output, layer=index):
            captured[f'block_{layer}'] = output[:, -1].detach().float().cpu().numpy()

        handles.append(block.register_forward_hook(save_output))
    try:
        with torch.inference_mode():
            _, final_state = core(sequence, return_hidden_states=True)
            logits = core.lm_head(final_state[:, -1])
    finally:
        for handle in handles:
            handle.remove()
    captured['final_norm'] = final_state[:, -1].detach().float().cpu().numpy()
    return logits.detach(), captured


def run_one(config, algorithm, sample_batch, out, device='cpu',
            regression_target=None):
    """Train one model, fit probes on probe families, and test once."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    fabric = L.Fabric(accelerator=device, devices=1, precision=config['precision'])
    fabric.launch()
    model = build(config, algorithm, fabric)
    core = model.model.module
    generator = torch.Generator().manual_seed(config['seed'] + 9000)
    training = []
    training_families = set()
    for step in range(1, config['steps'] + 1):
        delay = config['train_delays'][int(torch.randint(
            len(config['train_delays']), (), generator=generator))]
        sequence, families, _ = sample_batch(
            config['batch_size'], delay, generator, 'train', config['seed'])
        training_families.update(families)
        model.train()
        with loss_context(model, sequence, config):
            losses = backward_batch(model, sequence.to(fabric.device), config['batch_size'])
        norm = model.optimizer_step(grad_clip=config['grad_clip'])
        if norm is not None and not torch.isfinite(norm):
            raise RuntimeError(f'Non-finite gradient norm at step {step}.')
        training.append({
            'step': step, 'delay': delay,
            **{name: float(value) for name, value in losses.items()},
            'grad_norm': None if norm is None else float(norm),
        })

    def collect(split, delay):
        seed_offsets = {
            'probe_train': 2_000_000, 'validation': 3_000_000, 'test': 4_000_000,
        }
        data_generator = torch.Generator().manual_seed(
            seed_offsets[split] + config['seed'] * 1009 + delay)
        sequence, families, extra = sample_batch(
            config['eval_examples'], delay, data_generator, split, config['seed'])
        features, labels, predictions = {}, [], []
        model.eval()
        for chunk in sequence.split(config['batch_size']):
            logits, hidden = hidden_features(model, chunk[:, :-2].to(fabric.device))
            target = chunk[:, -2].to(fabric.device)
            labels.append(target.cpu().numpy())
            predictions.append(logits.argmax(-1).cpu().numpy())
            for site, values in hidden.items():
                features.setdefault(site, []).append(values)
        features = {site: np.concatenate(parts) for site, parts in features.items()}
        labels = np.concatenate(labels)
        if regression_target is not None:
            regression = regression_target(sequence, extra)
        else:
            regression = None
        return (sequence, families, features, labels, np.concatenate(predictions),
                regression)

    validation = {}
    validation_families = set()
    for delay in config['validation_delays']:
        _, families, _, labels, predictions, _ = collect('validation', delay)
        validation_families.update(families)
        validation[str(delay)] = float(np.mean(predictions == labels))

    probe_records = [collect('probe_train', delay) for delay in config['probe_delays']]
    probe_families = set().union(*(set(record[1]) for record in probe_records))
    if training_families & probe_families:
        raise ValueError('Training and probe-fit family hashes overlap.')
    if training_families & validation_families:
        raise ValueError('Training and validation family hashes overlap.')
    if probe_families & validation_families:
        raise ValueError('Probe-fit and validation family hashes overlap.')
    sites = probe_records[0][2]
    probe_x = {
        site: np.concatenate([record[2][site] for record in probe_records])
        for site in sites
    }
    probe_y = np.concatenate([record[3] for record in probe_records])
    classifiers = {}
    for site, values in probe_x.items():
        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=config['seed']),
        )
        classifier.fit(values, probe_y)
        classifiers[site] = classifier

    regressors = {}
    if regression_target is not None:
        regression_y = np.concatenate([record[5] for record in probe_records])
        for site, values in probe_x.items():
            regressor = make_pipeline(StandardScaler(), Ridge(alpha=1.))
            regressor.fit(values, regression_y)
            regressors[site] = regressor

    result = {
        'status': 'completed', 'algorithm': algorithm,
        'device': str(fabric.device),
        'seed': config['seed'], 'steps': config['steps'],
        'config': config, 'validation': validation,
        'in_distribution_gate': all(
            validation[str(delay)] >= .95 for delay in config['train_delays']
        ),
        'test': {},
    }
    for delay in config['eval_delays']:
        sequence, families, features, labels, answer_prediction, regression_y = collect('test', delay)
        if training_families & set(families):
            raise ValueError('Training and test family hashes overlap.')
        if probe_families & set(families):
            raise ValueError('Probe-fit and test family hashes overlap.')
        if validation_families & set(families):
            raise ValueError('Validation and test family hashes overlap.')
        delay_result = {
            'answer_accuracy': float(np.mean(answer_prediction == labels)),
            'examples': len(labels), 'families': len(families),
            'in_training_delays': delay in config['train_delays'],
            'probes': {},
        }
        for site, classifier in classifiers.items():
            delay_result['probes'][site] = {
                'accuracy': float(np.mean(classifier.predict(features[site]) == labels))
            }
        if regression_target is not None:
            for site, regressor in regressors.items():
                prediction = regressor.predict(features[site])
                delay_result['probes'][site]['posterior_mse'] = float(
                    np.mean((prediction - regression_y) ** 2))
                delay_result['probes'][site]['posterior_r2'] = float(
                    r2_score(regression_y, prediction))
        result['test'][str(delay)] = delay_result

    torch.save(core.state_dict(), out / 'checkpoint.pt')
    (out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    (out / 'training.json').write_text(json.dumps(training, indent=2) + '\n')
    (out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def write_per_seed_csv(path, records, task_name):
    rows = []
    for record in records:
        for delay, metrics in record['result']['test'].items():
            rows.append({
                'task': task_name, 'condition': record['condition'],
                'algorithm': record['algorithm'], 'seed': record['result']['seed'],
                'delay': int(delay), 'answer_accuracy': metrics['answer_accuracy'],
                'in_training_delays': metrics['in_training_delays'],
                'probes': json.dumps(metrics['probes'], sort_keys=True),
            })
    if not rows:
        raise ValueError('Cannot write a result table without completed runs.')
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_plan(path, plan):
    import hashlib

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    plan_path = path / 'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError('This output directory already has a different immutable plan.')
    plan_path.write_text(json.dumps(plan, indent=2) + '\n')
    (path / 'plan.sha256').write_text(hashlib.sha256(plan_path.read_bytes()).hexdigest() + '\n')
