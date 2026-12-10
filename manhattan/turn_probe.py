"""Probe legality from a frozen state on the original matched route pairs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from manhattan.compression import LENGTHS, accuracy, matched_cases
from manhattan.data import graph_data, write_json
from manhattan.diagnostics import load_checkpoint, verify_upstream
from manhattan.information import prefix_features
from manhattan.information_data import collect_prefixes, continuation_pairs


def input_digest(data):
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def fit_examples(cache, manifest, evaluation, graph, test, count):
    test_origins = {pair[side][0] for pair in test["pairs"] for side in ("left", "right")}
    prefixes = collect_prefixes(cache, manifest, evaluation, graph)
    fit_pool = [item for item in prefixes if item[0][0] not in test_origins]
    pairs = continuation_pairs(fit_pool, graph, count)
    cases, common = matched_cases(pairs, graph, manifest["eos"])
    if len(pairs) != count or len(common) != count:
        raise ValueError("Insufficient origin-disjoint fit pairs at all three lengths.")
    return cases


def examples(cases):
    """Order rows by pair, candidate direction, then legal/illegal history."""
    rows, candidates = [], []
    for pair in cases:
        for positive, negative in (("left", "right"), ("right", "left")):
            suffix = pair[positive + "_suffix"]
            candidates.append(suffix[-1])
            rows.extend((tuple(pair[side]) + tuple(suffix[:-1]), label)
                        for side, label in ((positive, 1), (negative, -1)))
    return rows, candidates


def legality_probe(core, fabric, train, test, eos, batch_size):
    train_rows, train_candidates = examples(train)
    test_rows, test_candidates = examples(test)
    device = fabric.device
    train_candidates = torch.tensor(train_candidates, device=device)
    test_candidates = torch.tensor(test_candidates, device=device)
    x = prefix_features(core, fabric, train_rows, eos, batch_size).reshape(-1, 2, core.config.n_embd)
    z = prefix_features(core, fabric, test_rows, eos, batch_size).reshape(-1, 2, core.config.n_embd)
    train_flat = x.flatten(0, 1)
    center = train_flat.mean(0)
    scale = train_flat.std(0, unbiased=False).clamp_min(1e-8)
    x = (x - center) / scale
    z = (z - center) / scale
    labels = torch.tensor([1.0, -1.0], dtype=x.dtype, device=device)
    logits = torch.empty(z.shape[:2], dtype=z.dtype, device=device)
    support = {}
    for turn in test_candidates.unique().tolist():
        fit = x[train_candidates == turn].flatten(0, 1)
        n = len(fit)
        if n == 0:
            raise ValueError(f"No fit examples for candidate turn {turn}.")
        support[turn] = n // 2
        intercept = fit.mean(0)
        fit = fit - intercept
        penalty = fit.T @ fit / n
        penalty.diagonal().add_(0.01)
        weight = torch.linalg.solve(penalty, fit.T @ labels.repeat(n // 2) / n)
        keep = test_candidates == turn
        logits[keep] = (z[keep] - intercept) @ weight
    margins = (logits[:, 0] - logits[:, 1]).reshape(-1, 2)
    correct = ((margins > 0) + 0.5 * (margins == 0)).mean()
    classification = ((logits * labels > 0) + 0.5 * (logits == 0)).mean()
    return {
        "pairwise_accuracy": float(correct),
        "balanced_accuracy": float(classification),
        "fit_comparisons_by_turn": support,
        "pair_margins": margins.tolist(),
    }


def compare(paired):
    # The same held-out pairs, both candidate directions and all seeds stay together.
    def correct(margins):
        margins = np.asarray(margins)
        return ((margins > 0) + 0.5 * (margins == 0)).mean(axis=-1)

    by_readout = {}
    for method, key in (("probe", "pair_margins"), ("native", "native_margins")):
        by_readout[method] = np.asarray([
            [correct(nextlat[length][key]) - correct(ntp[length][key]) for length in LENGTHS]
            for ntp, nextlat in paired
        ])
    count = by_readout["probe"].shape[-1]
    samples = np.random.default_rng(729).integers(count, size=(10_000, count))

    def estimate(deltas):
        average = deltas.mean(axis=0)
        return {
            "gap_pp": (average.mean(axis=-1) * 100).tolist(),
            "gap_pp_by_seed": (deltas.mean(axis=-1) * 100).tolist(),
            "paired_route_bootstrap_95_percent_ci_pp_fixed_seeds": (
                np.quantile(average[:, samples].mean(axis=-1), [0.025, 0.975], axis=1).T * 100
            ).tolist(),
        }

    return {
        **{name: estimate(deltas) for name, deltas in by_readout.items()},
        "probe_gap_minus_native_gap": estimate(by_readout["probe"] - by_readout["native"]),
    }


@torch.inference_mode()
def run(args):
    eval_bytes = (args.data / "evaluation.json").read_bytes()
    eval_hash = hashlib.sha256(eval_bytes).hexdigest()
    test = json.loads((args.prior / "inputs.json").read_text())
    summary = json.loads((args.prior / "summary.json").read_text())
    if (input_digest(test), eval_hash) != (args.expected_inputs, summary["original_evaluation_sha256"]):
        raise ValueError("The held-out inputs differ from the completed evaluation.")
    if summary["inputs_sha256"] != args.expected_inputs:
        raise ValueError("The previous summary and held-out inputs differ.")
    manifest = json.loads((args.data / "manifest.json").read_text())
    _, graph = graph_data(args.cache)
    train = fit_examples(args.cache, manifest, json.loads(eval_bytes), graph, test, args.fit_pairs)
    fitted = {
        "test_inputs_sha256": args.expected_inputs,
        "fit_cases_sha256": input_digest(train),
        "fit_pairs": args.fit_pairs,
        "test_pairs": len(test["pairs"]),
        "shared_turns": [length - 1 for length in LENGTHS],
        "seed_order": args.seeds,
    }
    print("TURN_PROBE_INPUTS", json.dumps(fitted), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "fit_cases.json", train)
    commit = verify_upstream()
    rows, paired = [], []
    for seed in args.seeds:
        arms = []
        for arm in ("gpt", "nextlat"):
            model, fabric, settings, _ = load_checkpoint(
                args.root / f"seed-{seed}" / arm, manifest, eval_hash, commit
            )
            prior = json.loads((args.prior / f"seed-{seed}-{arm}.json").read_text())
            if (seed, arm, settings["steps"], args.expected_inputs) != (
                prior["seed"], prior["arm"], prior["step"], prior["inputs_sha256"]
            ) or (settings["seed"], settings["algorithm"]) != (seed, arm):
                raise ValueError("Readout and native scores must use the same checkpoints.")

            scores, metrics = {}, {}
            for length in LENGTHS:
                test_cases = test["cases"][str(length)]
                native = prior["pair_scores"][str(length - 1)]
                if [case["pair_id"] for case in test_cases] != [case["pair_id"] for case in native]:
                    raise ValueError("The probe and native scores must have identical pair order.")
                readout = legality_probe(
                    model.model.module, fabric, train[length], test_cases, manifest["eos"], args.batch_size
                )
                scores[length] = {
                    "pair_margins": readout.pop("pair_margins"),
                    "native_margins": [record["final_turn_margins"] for record in native],
                }
                metrics[length - 1] = {**readout, "native_accuracy": accuracy(native)["final_turn_accuracy"]}
            row = {"seed": seed, "arm": arm, "step": settings["steps"], "device": str(fabric.device),
                   "by_shared_turns": metrics}
            write_json(args.out / f"seed-{seed}-{arm}.json", {**row, "scores_by_suffix_length": scores})
            print("TURN_PROBE_RESULT", json.dumps(row), flush=True)
            rows.append(row)
            arms.append(scores)
            del model, fabric
        paired.append(arms)
    write_json(args.out / "summary.json", {**fitted, "comparisons": compare(paired), "results": rows})
    print("TURN_PROBE_COMPLETE", args.out / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "cache", "prior", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--expected-inputs", required=True)
    parser.add_argument("--fit-pairs", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    if min(args.fit_pairs, args.batch_size) <= 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive evaluation sizes and unique seeds.")
    run(args)


if __name__ == "__main__":
    main()
