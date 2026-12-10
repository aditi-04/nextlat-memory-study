"""Run one matched Manhattan objective condition and score the original held-out tests."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from manhattan.compression import LENGTHS, accuracy, effective_rank, rank_blocks, score_cases
from manhattan.data import graph_data, write_json
from manhattan.diagnostics import load_checkpoint, verify_upstream
from manhattan.route_preference import illegal_scores, ordinary_prefixes
from manhattan.route_generalization import evaluate_cases, route_cohorts, summarize
from manhattan.readout_interventions import prefix_outputs
from manhattan.train import main as train
from manhattan.turn_probe import input_digest, legality_probe


LOW_WEIGHTS = {"weight-005": (0.05, 0.005), "weight-010": (0.10, 0.010),
               "weight-025": (0.25, 0.025)}
NEW = {"smooth-l1": (1.0, 0.0), "kl": (0.0, 0.1), "half-weight": (0.5, 0.05),
       "double-weight": (2.0, 0.2), "mtp": None, **LOW_WEIGHTS}
SETTINGS = ("layers", "width", "heads", "horizon", "batch", "microbatch", "device")


@torch.inference_mode()
def assess(args, run, reference):
    source = args.root / "data"
    cache = args.root / "cache"
    manifest = json.loads((source / "manifest.json").read_text())
    evaluation = (source / "evaluation.json").read_bytes()
    original = args.root / "matched-continuations-and-probe"
    inputs = json.loads((original / "inputs.json").read_text())
    known = json.loads((original / "summary.json").read_text())
    digest = hashlib.sha256(evaluation).hexdigest()
    if (input_digest(inputs), digest) != (known["inputs_sha256"], known["original_evaluation_sha256"]):
        raise ValueError("The previous Manhattan test inputs have changed.")
    model, fabric, settings, training = load_checkpoint(run, manifest, digest, verify_upstream())
    if any(settings[k] != reference[k] for k in (*SETTINGS, "seed", "steps")):
        raise ValueError("The training budget or architecture differs from the reference.")
    expected_weights = NEW.get(args.condition)
    if expected_weights is not None and (settings.get("lambda_mse"), settings.get("lambda_kl")) != expected_weights:
        raise ValueError("Checkpoint auxiliary loss weights differ from the requested condition.")
    eos = manifest["eos"]
    _, graph = graph_data(cache)
    blocks, _ = rank_blocks(cache, manifest, graph, 256)
    core = model.model.module
    test_routes = ordinary_prefixes(cache, manifest, inputs, graph, 512)
    logit, _ = prefix_outputs(core, fabric, test_routes, eos, 64)
    turns = sorted({turn for edges in graph.values() for turn in edges})
    illegal = illegal_scores(logit, [node for _, node in test_routes], graph, turns)
    stage = training["checkpoints"][str(settings["steps"])]
    raw = {length - 1: score_cases(core, fabric, inputs["cases"][str(length)], eos, 16)
           for length in LENGTHS}
    probe_root = args.root / "matched-turn-probe"
    probe_summary = json.loads((probe_root / "summary.json").read_text())
    fit_cases = json.loads((probe_root / "fit_cases.json").read_text())
    if (input_digest(fit_cases), known["inputs_sha256"]) != (
        probe_summary["fit_cases_sha256"], probe_summary["test_inputs_sha256"]
    ):
        raise ValueError("Existing turn probe splits no longer match.")
    hardest = str(max(LENGTHS))
    probe = legality_probe(core, fabric, fit_cases[hardest], inputs["cases"][hardest], eos, 24)
    row = {
        "condition": args.condition, "seed": settings["seed"], "steps": settings["steps"],
        "same_state_cosine_distance": stage["same_cosine_distance"],
        "different_state_cosine_distance": stage["different_cosine_distance"],
        "ordinary_top1_legal": stage["legal_turn_accuracy"],
        "ordinary_illegal_mass_given_turn_pct": sum(illegal["illegal_mass_given_turn"]) / len(test_routes),
        "ordinary_inputs_sha256": input_digest(test_routes), "matched_inputs_sha256": known["inputs_sha256"],
        "effective_rank": effective_rank(core, fabric, blocks, 8),
        "hardest_turn_legality_probe": probe["pairwise_accuracy"],
        "parameter_count": sum(p.numel() for p in core.parameters()),
        "training_a100_hours": stage["training_a100_hours"],
        "matched_scores": {h: accuracy(scores) for h, scores in raw.items()},
    }
    if args.route_generalization:
        route_root = args.root / "route-generalization"
        route_inputs = json.loads((route_root / "inputs.json").read_text())
        route_hash = input_digest(route_inputs)
        route_summary = json.loads((route_root / "summary.json").read_text())
        if route_hash != route_summary["inputs_sha256"]:
            raise ValueError("Route-shift inputs differ from the original frozen evaluation.")
        row["route_generalization"] = {
            "inputs_sha256": route_hash,
            "metrics": {name: summarize(evaluate_cases(core, fabric, cases, graph, eos, 64,
                                                       route_inputs["horizon"]))
                        for name, cases in route_cohorts(route_inputs).items()},
        }
    return {**row, "pair_scores": raw}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--condition", choices=("gpt", "full", *NEW), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--route-generalization", action="store_true")
    args = parser.parse_args()
    seed_dir = args.root / f"seed-{args.seed}"
    reference = json.loads((seed_dir / "nextlat/settings.json").read_text())
    baseline = json.loads((seed_dir / "gpt/settings.json").read_text())
    if any(reference[k] != baseline[k] for k in (*SETTINGS, "seed", "steps", "data")):
        raise ValueError("Existing reference models are not matched.")
    study = args.root / "objective-study" / f"seed-{args.seed}"
    study.mkdir(parents=True, exist_ok=True)
    report = study / f"{args.condition}.json"
    if report.is_file():
        result = json.loads(report.read_text())
        if args.route_generalization and "route_generalization" not in result:
            raise ValueError("The saved condition has no route-shift metrics.")
        print("MANHATTAN_OBJECTIVE_RESULT", report, flush=True)
        return
    if args.condition in NEW:
        run = study / args.condition
        algorithm = "mtp" if args.condition == "mtp" else "nextlat"
        command = ["--algorithm", algorithm,
                   "--out", str(run), "--cache", str(args.root / "cache"),
                   "--data", str(args.root / "data"), "--seed", str(args.seed), "--suffix-samples", "0"]
        for name in SETTINGS:
            command.extend((f"--{name}", str(reference[name])))
        command.extend(("--max-steps", str(reference["steps"])))
        if algorithm == "nextlat":
            hidden, kl = NEW[args.condition]
            command.extend(("--lambda-mse", str(hidden), "--lambda-kl", str(kl)))
        if not (run / "results.json").is_file():
            train(command)
    else:
        run = seed_dir / ("gpt" if args.condition == "gpt" else "nextlat")

    row = assess(args, run, reference)
    write_json(report, row)
    print("MANHATTAN_OBJECTIVE_RESULT", json.dumps({k: v for k, v in row.items() if k != "pair_scores"}), flush=True)


if __name__ == "__main__":
    main()
