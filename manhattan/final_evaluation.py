"""Evaluate saved Manhattan checkpoints on the frozen route cohorts and training milestones."""
import argparse
from collections import Counter
import hashlib
from itertools import islice
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
import torch
from torch.nn import functional as F

from manhattan.compression import accuracy, effective_rank, rank_blocks, score_cases
from manhattan.data import graph_data, routes, write_json
from manhattan.diagnostics import follow_turns, load_checkpoint, verify_upstream
from manhattan.objective_study import NEW
from manhattan.readout_interventions import prefix_outputs
from manhattan.route_generalization import (
    evaluate_cases, greedy_rollouts, route_cohorts, summarize, trace_route,
)
from manhattan.route_preference import illegal_scores, ordinary_prefixes
from manhattan.train import decode
from manhattan.turn_probe import input_digest

CONFIG = json.loads(Path(__file__).with_suffix(".json").read_text())


def calibration_cases(cache, manifest, inputs, cohorts, graph):
    """Use distinct OD pairs from a reserved segment of the same held-out shard."""
    if manifest["eval_shard"] in manifest["train_shards"]:
        raise ValueError("Calibration uses a training shard.")
    limit = min(CONFIG["calibration_candidate_limit"], inputs["random_walk_skip"])
    used = {tuple(case["prefix"][:2]) for cases in cohorts.values() for case in cases}
    eos, steps = manifest["eos"], inputs["prefix_turns"]
    cal = []
    for route in islice(routes(cache, manifest["eval_shard"]), limit):
        od = tuple(route[:2])
        if od in used or len(route) <= steps + 3:
            continue
        nodes = trace_route(route, graph, eos)
        if nodes is None or route[1] in nodes[:steps + 1]:
            continue
        used.add(od)
        cal.append({"prefix": route[:steps + 2], "node": nodes[steps],
                    "next_turn": route[steps + 2]})
        if len(cal) == CONFIG["calibration_examples"]:
            return cal
    raise ValueError(f"Only {len(cal)} disjoint calibration routes found before offset {limit}.")


def temperature_fit(logits, targets):
    x = logits.detach().cpu().numpy().astype(np.float64)
    y = targets.detach().cpu().numpy()
    idx = np.arange(len(x))
    lo, hi = np.log(CONFIG["temperature_bounds"])

    def nll(log_temperature):
        scaled = x * np.exp(-log_temperature)
        return float(np.mean(logsumexp(scaled, axis=1) - scaled[idx, y]))

    fit = minimize_scalar(nll, bounds=(lo, hi), method="bounded")
    if not fit.success:
        raise RuntimeError(f"Temperature fit failed: {fit.message}")
    return {"temperature": float(np.exp(fit.x)), "nll_raw": nll(0.0),
            "nll_calibrated": nll(fit.x), "n": len(y)}


def logits_for(core, fabric, cases, eos, batch):
    return prefix_outputs(core, fabric, [(c["prefix"], c["node"]) for c in cases], eos, batch)[0]


def prediction_metrics(logits, targets, nodes, graph, turns):
    logs = logits.log_softmax(-1)
    probability, best = logs.max(-1)
    turn_log = logits[:, turns].log_softmax(-1)
    target_log = logs.gather(1, targets[:, None]).squeeze(1)
    nll = -target_log
    confidence = probability.exp()
    correct = best.eq(targets)
    bins = torch.clamp((confidence * CONFIG["ece_bins"]).long(), max=CONFIG["ece_bins"] - 1)
    out = {**illegal_scores(logits, nodes, graph, turns),
           "entropy_full_nats": (-(logs.exp() * logs).sum(1)).tolist(),
           "entropy_turn_nats": (-(turn_log.exp() * turn_log).sum(1)).tolist(),
           "top1_legal_pct": [100.0 * (token in graph[node]) for token, node in zip(best.tolist(), nodes)],
           "nll": nll.tolist(), "confidence": confidence.tolist(), "correct": correct.tolist(),
           "brier": (logs.mul(2).exp().sum(1) - 2 * target_log.exp() + 1).tolist(),
           "ece_bin": bins.tolist()}
    return out


def oracle_metrics(rows):
    n = len(rows)
    return {"n": n, "rollout_outcomes": dict(Counter(r["status"] for r in rows)),
            "strict_success_pct": 100 * np.mean([r["status"] == "success" for r in rows]),
            "ever_reached_pct": 100 * np.mean([r["reached"] for r in rows])}


def geometry(core, fabric, pairs):
    result = []
    for index, pair in enumerate(pairs):
        prefixes = torch.tensor([pair["left"], pair["right"]], device=fabric.device)
        states, logs = decode(core, prefixes, fabric)
        distance = 1 - F.cosine_similarity(states[0], states[1], dim=0)
        mixture = torch.logsumexp(logs, dim=0) - np.log(2)
        js = (logs.exp() * (logs - mixture)).sum(-1).mean()
        result.append({"pair": index, "cosine": float(distance), "js_nats": float(js)})
    return result


def checkpoint_path(root, seed, condition):
    if condition in ("gpt", "full"):
        return root / f"seed-{seed}" / {"gpt": "gpt", "full": "nextlat"}[condition]
    return root / "objective-study" / f"seed-{seed}" / condition


def validate_settings(settings, reference, condition, seed):
    keys = ("layers", "width", "heads", "horizon", "batch", "microbatch", "device", "steps", "data")
    if any(settings[k] != reference[k] for k in keys) or settings["seed"] != seed:
        raise ValueError(f"Run {condition} seed {seed} is not matched.")
    label = condition if condition in ("gpt", "mtp") else "nextlat"
    if settings["algorithm"] != label or settings["steps"] != CONFIG["training_steps"]:
        raise ValueError("Checkpoint algorithm or step does not match the final study.")
    if label == "nextlat":
        expected = (1.0, 0.1) if condition == "full" else NEW[condition]
        if (settings.get("lambda_mse", 1.0), settings.get("lambda_kl", 0.1)) != expected:
            raise ValueError("Unexpected NextLat loss coefficients.")


def objective_curves(model, fabric, blocks):
    losses = []
    # NextLat's no-backward path still sets requires_grad on detached activations.
    with torch.no_grad():
        for start in range(0, len(blocks), 4):
            batch = torch.tensor(blocks[start:start + 4].astype(np.int64), device=fabric.device)
            with fabric.autocast():
                row = model.compute_loss(batch, backpropagate=False)
            keys = {"loss", "next_token_loss", "mse_loss", "kl_loss", "mtp_loss"}
            wanted = {k: float(v) for k, v in row.items() if k in keys}
            if hasattr(model.model.module, "mtp_heads"):
                wanted["mtp_loss"] = wanted["loss"] - wanted["next_token_loss"]
            losses.append(wanted)
    return {k: float(np.mean([r[k] for r in losses])) for k in losses[0]}


def run(args):
    root, seed, condition = args.root, args.seed, args.condition
    source, cache = root / "data", root / "cache"
    manifest = json.loads((source / "manifest.json").read_text())
    eval_bytes = (source / "evaluation.json").read_bytes()
    eval_sha = hashlib.sha256(eval_bytes).hexdigest()
    original = json.loads(eval_bytes)
    eos = manifest["eos"]
    _, graph = graph_data(cache)
    if any(eos in edges for edges in graph.values()):
        raise ValueError("EOS overlaps with a graph turn token.")
    matched = json.loads((root / "matched-continuations-and-probe/inputs.json").read_text())
    objective_path = root / "objective-study" / f"seed-{seed}" / f"{condition}.json"
    objective = json.loads(objective_path.read_text())
    if (objective["seed"], objective["condition"], objective["steps"]) != (
        seed, condition, CONFIG["training_steps"]
    ) or input_digest(matched) != objective["matched_inputs_sha256"]:
        raise ValueError("The saved objective record and matched test inputs do not agree.")
    hard = matched["cases"]["4"]
    cp = checkpoint_path(root, seed, condition)
    reference = json.loads((root / f"seed-{seed}/gpt/settings.json").read_text())
    settings = json.loads((cp / "settings.json").read_text())
    validate_settings(settings, reference, condition, seed)
    commit = verify_upstream()
    out = root / "final-manhattan" / f"seed-{seed}"
    path = out / f"{condition}-{args.phase}.json"
    if path.is_file():
        print("FINAL_EVAL_EXISTS", path, flush=True)
        return

    if args.phase in ("curves", "curves-cpu"):
        blocks, _ = rank_blocks(cache, manifest, graph, CONFIG["trajectory_rank_blocks"])
        test = ordinary_prefixes(cache, manifest, matched, graph, 512)
        if input_digest(test) != objective["ordinary_inputs_sha256"]:
            raise ValueError("Training-stage legality uses a different ordinary test set.")
        turns = sorted({turn for edges in graph.values() for turn in edges})
        recorded = json.loads((cp / "results.json").read_text())["checkpoints"]
        steps = sorted(map(int, recorded))
        entries = []
        for step in steps:
            if not (cp / f"step-{step:07d}.pt").is_file():
                continue
            model, fabric, _, _ = load_checkpoint(cp, manifest, eval_sha, commit,
                                                 step=step, device=args.device)
            if fabric.device.type == "cpu":
                torch.set_num_threads(args.threads)
            core = model.model.module
            with torch.no_grad():
                logits, _ = prefix_outputs(core, fabric, test, eos, 64)
                illegal = illegal_scores(logits, [node for _, node in test], graph, turns)
                rank = effective_rank(core, fabric, blocks, 8)
                hard_rows = score_cases(core, fabric, hard, eos, 16)
                curve = {"step": step, "effective_rank": rank,
                         "illegal_pct": np.mean(illegal["illegal_mass_given_turn"]),
                         "three_turn_accuracy": accuracy(hard_rows)["final_turn_accuracy"],
                         "heldout_losses": objective_curves(model, fabric,
                                                           blocks[:CONFIG["trajectory_loss_blocks"]])}
            entries.append(curve)
            del model, core, fabric, logits
        result = {"available_steps": [r["step"] for r in entries], "recorded_steps": steps,
                  "rank_blocks_sha256": hashlib.sha256(blocks.tobytes()).hexdigest(),
                  "milestones": entries}
    else:
        input_dir = root / "route-generalization"
        inputs = json.loads((input_dir / "inputs.json").read_text())
        digest = input_digest(inputs)
        if digest != CONFIG["route_inputs_sha256"]:
            raise ValueError("Wrong frozen route input digest.")
        cohorts = route_cohorts(inputs)
        horizon = inputs["horizon"]
        if horizon + max(len(c["prefix"]) for cs in cohorts.values() for c in cs) > manifest["block_size"]:
            raise ValueError("A rollout could exceed the available context.")
        for cases in cohorts.values():
            for c in cases:
                prefix = c["prefix"]
                node, failure = follow_turns(graph, prefix[0], prefix[1], eos, prefix[2:])
                if (failure is not None or node != c["node"] or node == prefix[1]
                        or c["next_turn"] not in graph[node] or eos in prefix):
                    raise ValueError("Invalid held-out route prefix or target.")
        model, fabric, _, training = load_checkpoint(cp, manifest, eval_sha, commit,
                                                     device=args.device)
        core = model.model.module
        if fabric.device.type == "cpu":
            torch.set_num_threads(args.threads)
        result = {"route_inputs_sha256": digest, "prefix_turns": inputs["prefix_turns"],
                  "rollout_token_budget": horizon}
        with torch.no_grad():
            if args.phase in ("routes", "navigation-cpu"):
                cpu_rollouts = args.phase == "navigation-cpu"
                stage = training["checkpoints"][str(settings["steps"])]
                result["objective"] = objective
                result["recorded_training_metrics"] = stage
                archived = input_dir / f"seed-{seed}-{'nextlat' if condition == 'full' else condition}.json"
                if cpu_rollouts:
                    result["cached_parity_checks"] = {}
                    for name, cases in cohorts.items():
                        probe = cases[::max(1, len(cases) // 8)][:8]
                        for oracle in (False, True) if condition in ("gpt", "full") else (False,):
                            reference_rows = greedy_rollouts(core, fabric, probe, graph, eos, args.batch,
                                                            horizon, oracle=oracle)
                            cached_rows = greedy_rollouts(core, fabric, probe, graph, eos, args.batch,
                                                         horizon, oracle=oracle, cached=True)
                            if reference_rows != cached_rows:
                                raise RuntimeError(f"Cached rollout parity failed on {name}, oracle={oracle}.")
                            result["cached_parity_checks"][f"{name}/{oracle}"] = len(probe)
                if condition in ("gpt", "full") and archived.is_file() and not cpu_rollouts:
                    previous = json.loads(archived.read_text())
                    if (previous["inputs_sha256"], previous["seed"], previous["step"], previous["arm"]) != (
                        digest, seed, settings["steps"], {"gpt": "gpt", "full": "nextlat"}[condition]
                    ) or any(len(previous["cases"][k]) != len(v) for k, v in cohorts.items()):
                        raise ValueError("Archived route rows do not match.")
                    rows = previous["cases"]
                    result["route_source"] = "archived"
                else:
                    rows = {k: evaluate_cases(core, fabric, v, graph, eos, args.batch, horizon,
                                              cached=cpu_rollouts) for k, v in cohorts.items()}
                    result["route_source"] = "cpu_fp32_cached" if cpu_rollouts else "reevaluated"
                result["route_cases"] = rows
                result["route_metrics"] = {k: summarize(v) for k, v in rows.items()}
                if cpu_rollouts and condition in ("gpt", "full"):
                    oracle = {k: greedy_rollouts(core, fabric, v, graph, eos, args.batch, horizon,
                                                oracle=True, cached=True) for k, v in cohorts.items()}
                    result["oracle_cases"] = oracle
                    result["oracle_metrics"] = {k: oracle_metrics(v) for k, v in oracle.items()}
                if "route_generalization" in objective and not cpu_rollouts:
                    prior = objective["route_generalization"]
                    if digest != prior["inputs_sha256"]:
                        raise ValueError("Low-weight route hash differs from the archived run.")
                    result["maximum_absolute_replay_delta_pp"] = float(max(
                        abs(result["route_metrics"][k][m] - prior["metrics"][k][m])
                        for k in rows for m in ("illegal_mass_given_turn_pct", "top1_legal_pct",
                                                "strict_success_pct", "ever_reached_pct")))
            else:
                calibration = calibration_cases(cache, manifest, inputs, cohorts, graph)
                cal_logits = logits_for(core, fabric, calibration, eos, args.batch)
                targets = torch.tensor([c["next_turn"] for c in calibration], device=fabric.device)
                fit = temperature_fit(cal_logits, targets)
                fit["inputs_sha256"] = input_digest(calibration)
                turns = sorted({turn for edges in graph.values() for turn in edges})
                result["calibration"] = fit
                result["calibration_cases"] = calibration
                result["calibrated_test"] = {}
                for name, cases in cohorts.items():
                    logits = logits_for(core, fabric, cases, eos, args.batch)
                    targets = torch.tensor([c["next_turn"] for c in cases], device=fabric.device)
                    nodes = [c["node"] for c in cases]
                    result["calibrated_test"][name] = {
                        label: prediction_metrics(logits / temp, targets, nodes, graph, turns)
                        for label, temp in (("raw", 1.0), ("calibrated", fit["temperature"]))}
                result["geometry"] = {k: geometry(core, fabric, original[k]) for k in ("same", "different")}
                if args.phase == "diagnostics" and condition in ("gpt", "full"):
                    rows = {k: greedy_rollouts(core, fabric, v, graph, eos, args.batch, horizon,
                                              oracle=True) for k, v in cohorts.items()}
                    result["oracle_cases"] = rows
                    result["oracle_metrics"] = {k: oracle_metrics(v) for k, v in rows.items()}
    out.mkdir(parents=True, exist_ok=True)
    payload = {"seed": seed, "condition": condition, "phase": args.phase, "settings": settings,
               "evaluation_sha256": eval_sha, "config": CONFIG,
               "inference": {"device": str(args.device or settings["device"]),
                             "gpu": torch.cuda.get_device_name() if (args.device or settings["device"]) == "cuda" else None,
                             "torch": str(torch.__version__)}, **result}
    atomic = path.with_suffix(".tmp")
    write_json(atomic, payload)
    atomic.replace(path)
    print("FINAL_EVAL_COMPLETE", path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=CONFIG["seeds"], required=True)
    parser.add_argument("--condition", choices=CONFIG["conditions"], required=True)
    parser.add_argument("--phase", choices=("routes", "diagnostics", "curves", "curves-cpu", "screen", "navigation-cpu"), required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)
    run(parser.parse_args())
