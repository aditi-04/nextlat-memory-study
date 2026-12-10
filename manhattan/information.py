"""Evaluate matched continuations and frozen-state location decodability."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from manhattan.compression import LENGTHS, accuracy, score_cases
from manhattan.data import graph_data, write_json
from manhattan.diagnostics import load_checkpoint, verify_upstream
from manhattan.information_data import make_inputs
from manhattan.train import prediction_states


def prefix_features(core, fabric, examples, eos, batch_size):
    features = []
    for start in range(0, len(examples), batch_size):
        prefixes = [prefix for prefix, _ in examples[start:start + batch_size]]
        lengths = [len(prefix) for prefix in prefixes]
        width = max(lengths)
        tokens = torch.tensor([list(prefix) + [eos] * (width - len(prefix)) for prefix in prefixes],
                              device=fabric.device)
        with fabric.autocast():
            states = prediction_states(core, tokens)
        last = torch.tensor(lengths, device=fabric.device) - 1
        features.append(states[torch.arange(len(prefixes), device=fabric.device), last].float())
    return torch.cat(features).double()


def probe_location(core, fabric, inputs, eos, batch_size):
    train, test = inputs["train"], inputs["test"]
    classes = len(inputs["classes"])
    x = prefix_features(core, fabric, train, eos, batch_size)
    test_x = prefix_features(core, fabric, test, eos, batch_size)
    device = fabric.device
    y = torch.tensor([label for _, label in train], device=device)
    test_y = torch.tensor([label for _, label in test], device=device)
    target = torch.nn.functional.one_hot(y, num_classes=classes).double()

    center = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-8)
    x = (x - center) / scale
    # Apply the same ridge penalty per training example to every frozen checkpoint.
    covariance = (x.T @ x) / len(x)
    covariance.diagonal().add_(0.01)
    weights = torch.linalg.solve(covariance, (x.T @ target) / len(x))
    scores = ((test_x - center) / scale) @ weights + target.mean(0)
    top = scores.topk(min(5, classes), dim=1).indices
    correct = top[:, 0] == test_y
    return {
        "top1": float(correct.double().mean()),
        "top5": float((top == test_y[:, None]).any(dim=1).double().mean()),
        "test_correct": correct.tolist(),
    }


def paired_summary(results, interval_seed=681):
    looked_up = {(row["seed"], row["arm"]): row for row in results}
    seeds = sorted({row["seed"] for row in results})
    continuation_deltas, probe_deltas = [], []
    for seed in seeds:
        ntp, nextlat = (looked_up[seed, arm] for arm in ("gpt", "nextlat"))
        diffs = []
        for shared in (length - 1 for length in LENGTHS):
            scores = []
            for row in (ntp, nextlat):
                margins = np.asarray([rec["final_turn_margins"]
                                      for rec in row["pair_scores"][shared]])
                scores.append(((margins > 0) + 0.5 * (margins == 0)).mean(axis=1))
            diffs.append(scores[1] - scores[0])
        continuation_deltas.append(np.stack(diffs))
        probe_deltas.append(nextlat["probe"]["top1"] - ntp["probe"]["top1"])

    # Keep both directions, all lengths and all seeds for each resampled pair.
    average = np.mean(continuation_deltas, axis=0)
    contrast = average[-1] - average[0]
    rng = np.random.default_rng(interval_seed)
    samples = rng.integers(len(contrast), size=(10_000, len(contrast)))
    return {
        "seed_order": seeds,
        "continuation_gap_nextlat_minus_ntp_by_seed": np.mean(continuation_deltas, axis=2).tolist(),
        "continuation_gap_change_from_one_to_three_shared_turns": float(contrast.mean()),
        "paired_route_bootstrap_95_percent_ci_fixed_seeds": np.quantile(
            contrast[samples].mean(axis=1), [0.025, 0.975]
        ).tolist(),
        "probe_top1_gap_nextlat_minus_ntp_by_seed": probe_deltas,
    }


@torch.inference_mode()
def run(args):
    raw = (args.data / "evaluation.json").read_bytes()
    original_hash = hashlib.sha256(raw).hexdigest()
    manifest = json.loads((args.data / "manifest.json").read_text())
    _, graph = graph_data(args.cache)
    eos = manifest["eos"]
    inputs = make_inputs(args.cache, manifest, json.loads(raw), graph, args.pair_limit,
                         args.class_limit, args.train_per_class, args.test_per_class)
    input_hash = hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    classes = len(inputs["classes"])
    provenance = {
        "original_evaluation_sha256": original_hash, "inputs_sha256": input_hash,
        "pairs": len(inputs["pairs"]), "shared_turns": [length - 1 for length in LENGTHS],
        "probe_classes": classes, "probe_train_examples": len(inputs["train"]),
        "probe_test_examples": len(inputs["test"]), "probe_chance_top1": 1 / classes,
        "probe_test_origins": len({prefix[0] for prefix, _ in inputs["test"]}),
    }
    print("INFORMATION_INPUTS", json.dumps(provenance), flush=True)
    commit = verify_upstream()
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "inputs.json", inputs)
    results = []
    for seed in args.seeds:
        for arm in ("gpt", "nextlat"):
            model, fabric, settings, _ = load_checkpoint(
                args.root / f"seed-{seed}" / arm, manifest, original_hash, commit
            )
            if (settings["seed"], settings["algorithm"]) != (seed, arm):
                raise ValueError(f"Unexpected checkpoint identity for seed {seed} and {arm}.")
            core = model.model.module
            scored = {
                length - 1: score_cases(core, fabric, cases, eos, args.batch_size)
                for length, cases in inputs["cases"].items()
            }
            probe = probe_location(core, fabric, inputs, eos, args.batch_size)
            clean_probe = {key: probe[key] for key in ("top1", "top5")}
            result = {
                "seed": seed, "arm": arm, "step": settings["steps"], "device": str(fabric.device),
                "continuations_by_shared_turns": {k: accuracy(v) for k, v in scored.items()},
                "probe": clean_probe,
            }
            write_json(args.out / f"seed-{seed}-{arm}.json", {
                **result, "probe": probe, "pair_scores": scored, "inputs_sha256": input_hash,
            })
            results.append({**result, "pair_scores": scored})
            print("INFORMATION_RESULT", json.dumps(result), flush=True)
            del core, model, fabric
    write_json(args.out / "summary.json", {
        **provenance, "comparisons": paired_summary(results),
        "results": [{k: v for k, v in row.items() if k != "pair_scores"} for row in results],
    })
    print("INFORMATION_COMPLETE", args.out / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "cache", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--pair-limit", type=int, default=384)
    parser.add_argument("--class-limit", type=int, default=128)
    parser.add_argument("--train-per-class", type=int, default=24)
    parser.add_argument("--test-per-class", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    if (
        min(args.pair_limit, args.class_limit, args.train_per_class, args.test_per_class,
            args.batch_size) <= 0
        or len(set(args.seeds)) != len(args.seeds)
    ):
        parser.error("Use positive evaluation sizes and unique checkpoint seeds.")
    run(args)


if __name__ == "__main__":
    main()
