"""Separate legal detours from illegal turns on held-out Manhattan routes."""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from manhattan.compression import LENGTHS
from manhattan.data import graph_data, trace, write_json
from manhattan.diagnostics import follow_turns, load_checkpoint, verify_upstream
from manhattan.readout_checks import validation_routes
from manhattan.readout_interventions import as_accuracy, pair_margins, prefix_outputs
from manhattan.turn_probe import examples, input_digest


def distance_to(goal, incoming):
    distance = {goal: 0}
    queue = deque([goal])
    while queue:
        node = queue.popleft()
        for previous in incoming[node]:
            if previous not in distance:
                distance[previous] = distance[node] + 1
                queue.append(previous)
    return distance


def annotate(cases, graph, eos):
    incoming = defaultdict(set)
    for node, neighbors in graph.items():
        for successor in neighbors.values():
            incoming[successor].add(node)
    distances = {}
    decisions = []
    for pair in cases:
        goal = pair["left"][1]
        if goal != pair["right"][1]:
            raise ValueError("Matched histories must have the same destination.")
        if goal not in distances:
            distances[goal] = distance_to(goal, incoming)
        distance = distances[goal]
        for valid, invalid in (("left", "right"), ("right", "left")):
            suffix = pair[valid + "_suffix"]
            turn = suffix[-1]
            states = []
            for side in (valid, invalid):
                prefix = pair[side]
                moves = [*prefix[2:], *suffix[:-1]]
                node, failure = follow_turns(graph, prefix[0], goal, eos, moves)
                if failure is not None or node == goal or node not in distance:
                    raise ValueError("Decisive turns must start at reachable nonterminal states.")
                states.append(node)
            legal_node, illegal_node = states
            if turn not in graph[legal_node] or turn in graph[illegal_node]:
                raise ValueError("Candidate must be legal on exactly one side.")
            successor = graph[legal_node][turn]
            extra = 1 + distance[successor] - distance[legal_node] if successor in distance else None
            if extra is not None and extra < 0:
                raise ValueError("Shortest-path distances are inconsistent with the graph.")
            category = "unreachable" if extra is None else "shortest_path" if extra == 0 else "detour"
            decisions.append({
                "pair_id": pair["pair_id"], "legal_side": valid, "turn": turn, "states": states,
                "goal": goal, "extra_hops": extra, "category": category,
                "degrees": [len(graph[node]) for node in states],
            })
    return decisions


def ordinary_prefixes(cache, manifest, heldout, graph, count):
    routes = validation_routes(cache, manifest, heldout, count)
    rng = np.random.default_rng(721)
    examples = []
    for route in routes:
        nodes = trace(route, graph, manifest["eos"])
        early = min(3, len(nodes) - 2)
        options = [move for move in range(early, len(nodes) - 1) if nodes[move] != route[1]]
        move = int(rng.choice(options)) if options else 0
        if nodes[move] == route[1]:
            raise ValueError("Expected a nonterminal validation prefix.")
        examples.append((route[:move + 2], nodes[move]))
    return examples


def illegal_scores(logits, nodes, graph, turn_tokens):
    mask = torch.tensor([[turn not in graph[node] for turn in turn_tokens] for node in nodes],
                        device=logits.device)
    turn = logits[:, turn_tokens]
    highest = turn.argmax(1, keepdim=True)
    return {
        "illegal_mass_given_turn": ((turn.softmax(1) * mask).sum(1) * 100).tolist(),
        "illegal_mass_full_vocab": (
            ((turn - logits.logsumexp(1, keepdim=True)).exp() * mask).sum(1) * 100
        ).tolist(),
        "top_turn_illegal": (mask.gather(1, highest).squeeze(1).float() * 100).tolist(),
    }


def interval(point, bootstrap):
    bounds = np.quantile(bootstrap[np.isfinite(bootstrap)], [0.025, 0.975])
    return {"estimate": float(point), "ci95_fixed_seeds": bounds.tolist()}


def summarize(results, decisions):
    data = {(r["seed"], r["arm"]): r for r in results}
    seeds = sorted({r["seed"] for r in results})
    n_pairs = len(decisions) // 2
    rng = np.random.default_rng(233)
    samples = rng.integers(n_pairs, size=(10_000, n_pairs))
    accuracy = {arm: np.array([data[seed, arm]["margins"] for seed in seeds]) for arm in ("gpt", "nextlat")}
    accuracy = {arm: ((scores > 0) + 0.5 * (scores == 0)) * 100 for arm, scores in accuracy.items()}
    gap = accuracy["nextlat"] - accuracy["gpt"]
    labels = np.array([d["category"] for d in decisions]).reshape(n_pairs, 2)

    def group_mean(values, mask):
        totals = (values * mask).sum(axis=1)
        counts = mask.sum(axis=1)
        sampled_counts = counts[samples].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            estimates = totals[samples].sum(axis=1) / sampled_counts
        return totals.sum() / counts.sum(), estimates

    categories = {}
    contrasts = {}
    for name in np.unique(labels):
        pick = labels == name
        point, boot = group_mean(gap.mean(axis=0), pick)
        contrasts[name] = (point, boot)
        categories[name] = {
            "comparisons": int(pick.sum()),
            "route_pairs": int(pick.any(axis=1).sum()),
            "accuracy_pp": {arm: float(values[:, pick].mean()) for arm, values in accuracy.items()},
            "nextlat_minus_ntp_pp": {**interval(point, boot), "by_seed": gap[:, pick].mean(axis=1).tolist()},
        }

    deg = np.array([d["degrees"] for d in decisions]).reshape(n_pairs, 2, 2)
    weights, points, draws, strata = [], [], [], []
    for pair in np.unique(deg.reshape(-1, 2), axis=0):
        matches = (deg == pair).all(axis=-1)
        shortest = matches & (labels == "shortest_path")
        detour = matches & (labels == "detour")
        if min(shortest.any(axis=1).sum(), detour.any(axis=1).sum()) < 10:
            continue
        short_estimate, short_bootstrap = group_mean(gap.mean(axis=0), shortest)
        detour_estimate, detour_bootstrap = group_mean(gap.mean(axis=0), detour)
        weights.append(min(shortest.sum(), detour.sum()))
        points.append(detour_estimate - short_estimate)
        draws.append(detour_bootstrap - short_bootstrap)
        strata.append({"degrees": pair.tolist(), "shortest": int(shortest.sum()), "detour": int(detour.sum())})

    measures = {}
    for name in ("matched", "ordinary"):
        book = {}
        for metric in results[0][name]:
            scores = {arm: np.array([data[seed, arm][name][metric] for seed in seeds])
                      for arm in ("gpt", "nextlat")}
            clusters = n_pairs if name == "matched" else scores["gpt"].shape[-1]
            shape = (len(seeds), clusters, -1)
            differences = (scores["nextlat"].reshape(shape) - scores["gpt"].reshape(shape)).mean(axis=2)
            draws_for_measure = samples if name == "matched" else rng.integers(clusters, size=(10_000, clusters))
            draw_average = differences.mean(axis=0)[draws_for_measure].mean(axis=1)
            book[metric] = {
                "means_pp": {arm: float(value.mean()) for arm, value in scores.items()},
                "nextlat_minus_ntp_pp": {**interval(differences.mean(), draw_average),
                                        "by_seed": differences.mean(axis=1).tolist()},
            }
        measures[name] = book

    return {
        "decisive_turn_by_category": categories,
        "detour_gap_minus_shortest_gap_pp": interval(
            contrasts["detour"][0] - contrasts["shortest_path"][0],
            contrasts["detour"][1] - contrasts["shortest_path"][1],
        ),
        "degree_matched_interaction_pp": {
            **interval(np.average(points, weights=weights), np.average(draws, weights=weights, axis=0)),
            "strata": strata,
        } if weights else None,
        "illegal_turn_measures": measures,
    }


def run(args):
    manifest = json.loads((args.data / "manifest.json").read_text())
    prior = json.loads((args.prior / "summary.json").read_text())
    heldout = json.loads((args.prior / "inputs.json").read_text())
    eval_hash = hashlib.sha256((args.data / "evaluation.json").read_bytes()).hexdigest()
    if (input_digest(heldout), eval_hash) != (prior["inputs_sha256"], prior["original_evaluation_sha256"]):
        raise ValueError("The study requires the original held-out inputs.")
    length = max(LENGTHS)
    cases = heldout["cases"][str(length)]
    _, graph = graph_data(args.cache)
    eos = manifest["eos"]
    turn_tokens = sorted({turn for neighbors in graph.values() for turn in neighbors})
    decisions = annotate(cases, graph, eos)
    rows, turns = examples(cases)
    if turns != [d["turn"] for d in decisions]:
        raise ValueError("Graph labels and model inputs have different candidate order.")
    ordinary = ordinary_prefixes(args.cache, manifest, heldout, graph, args.validation_routes)
    ordinary_nodes = [node for _, node in ordinary]
    nodes = [node for d in decisions for node in d["states"]]
    details = {
        "shared_turns": length - 1, "route_pairs": len(cases), "ordinary_routes": len(ordinary),
        "category_counts": dict(Counter(d["category"] for d in decisions)),
        "original_input_sha256": prior["inputs_sha256"], "ordinary_sha256": input_digest(ordinary),
        "seed_order": args.seeds,
    }
    if not all(details["category_counts"].get(k) for k in ("shortest_path", "detour")):
        raise ValueError("Both route categories must have support.")
    print("ROUTE_PREFERENCE_INPUTS", json.dumps(details), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "decisions.json", decisions)
    original = {(r["seed"], r["arm"]): r for r in prior["results"]}
    commit = verify_upstream()
    results = []
    for seed in args.seeds:
        for arm in ("gpt", "nextlat"):
            model, fabric, settings, _ = load_checkpoint(
                args.root / f"seed-{seed}" / arm, manifest, eval_hash, commit)
            before = original[seed, arm]
            if (settings["seed"], settings["algorithm"], settings["steps"]) != (seed, arm, before["step"]):
                raise ValueError("A checkpoint differs from the saved evaluation.")
            logits, _ = prefix_outputs(model.model.module, fabric, rows, eos, 64)
            ordinary_logits, _ = prefix_outputs(model.model.module, fabric, ordinary, eos, 64)
            margins = pair_margins(logits, torch.tensor(turns, device=fabric.device))
            accuracy = as_accuracy(margins)
            if abs(accuracy - before["continuations_by_shared_turns"][str(length - 1)]["final_turn_accuracy"]) > 0.005:
                raise ValueError("The original decisive-turn accuracy was not reproduced.")
            row = {
                "seed": seed, "arm": arm, "step": settings["steps"], "device": str(fabric.device),
                "native_accuracy": accuracy, "margins": margins.tolist(),
                "matched": illegal_scores(logits, nodes, graph, turn_tokens),
                "ordinary": illegal_scores(ordinary_logits, ordinary_nodes, graph, turn_tokens),
            }
            write_json(args.out / f"seed-{seed}-{arm}.json", row)
            results.append(row)
            print("ROUTE_PREFERENCE_RESULT", json.dumps({
                k: row[k] for k in ("seed", "arm", "step", "device", "native_accuracy")
            }), flush=True)
    write_json(args.out / "summary.json", {**details, "comparisons": summarize(results, decisions)})
    print("ROUTE_PREFERENCE_COMPLETE", args.out / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "cache", "prior", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--validation-routes", type=int, default=512)
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args.validation_routes < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use a positive validation size and unique seeds.")
    run(args)


if __name__ == "__main__":
    main()
