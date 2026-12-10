"""Evaluate frozen Manhattan models under a shift in route policy."""
import argparse
from collections import Counter, defaultdict
import hashlib
import heapq
from itertools import islice
import json
from pathlib import Path

import numpy as np
import torch

from manhattan.data import graph_data, routes, write_json
from manhattan.diagnostics import load_checkpoint, verify_upstream
from manhattan.readout_interventions import prefix_outputs
from manhattan.route_cache import CachedRouteDecoder
from manhattan.route_preference import illegal_scores
from manhattan.turn_probe import input_digest


POLICIES = ("random_walk", "shortest_hops", "perturbed_hops")
PREFIX_TURNS = 8
HORIZON = 100


def training_pairs(blocks, graph, eos):
    """Read all endpoints visible in packed training, including truncated routes."""
    rows, delimiters = np.where(blocks[:, :-2] == eos)
    starts = np.concatenate((blocks[:, 0], blocks[rows, delimiters + 1]))
    goals = np.concatenate((blocks[:, 1], blocks[rows, delimiters + 2]))
    pairs = set(zip(map(int, starts), map(int, goals)))
    origins = set(map(int, starts))
    destinations = set(map(int, goals))
    # A final origin can appear alone in a packed block.
    origins.update(map(int, blocks[blocks[:, -2] == eos, -1]))
    if not pairs or (origins | destinations) - graph.keys():
        raise ValueError("Packed training data contain invalid route headers.")
    return pairs, origins, destinations


def incoming_edges(graph, seed):
    incoming = defaultdict(list)
    rng = np.random.default_rng(seed)
    for node, edges in sorted(graph.items()):
        for turn, target in sorted(edges.items()):
            incoming[target].append((node, turn, 1.0 + rng.exponential()))
    return incoming


def shortest_tree(incoming, goal, perturbed):
    distances, directions = {goal: 0.0}, {}
    queue = [(0.0, goal)]
    while queue:
        distance, node = heapq.heappop(queue)
        if distance != distances[node]:
            continue
        for source, turn, cost in incoming[node]:
            candidate = distance + (cost if perturbed else 1)
            if candidate < distances.get(source, float("inf")):
                distances[source] = candidate
                directions[source] = turn
                heapq.heappush(queue, (candidate, source))
    return distances, directions


def trace_route(route, graph, eos):
    if len(route) < 4 or route[-1] != eos:
        return None
    node, goal = route[:2]
    if node not in graph or goal not in graph:
        return None
    visited = [node]
    for turn in route[2:-1]:
        node = graph[node].get(turn)
        if node is None:
            return None
        visited.append(node)
    return visited if node == goal else None


def route_case(route, visited, steps, distances):
    node = visited[steps]
    return {
        "prefix": list(route[:2 + steps]), "node": node, "next_turn": route[2 + steps],
        "remaining_hops": int(distances[node]),
    }


def build_inputs(data, cache, public, limit, skip):
    manifest = json.loads((data / "manifest.json").read_text())
    if manifest["eval_shard"] in manifest["train_shards"]:
        raise ValueError("The random-walk evaluation shard was used for training.")
    meta, graph = graph_data(cache)
    eos = manifest["eos"]
    if meta["eos_token_id"] != eos or len(meta["word_to_id"]) != manifest["vocab_size"]:
        raise ValueError("The graph vocabulary differs from the trained vocabulary.")
    vocab = meta["word_to_id"]
    train_path = data / "train.npy"
    blocks = np.load(train_path, mmap_mode="r")
    if blocks.shape != (manifest["blocks"], manifest["block_size"]):
        raise ValueError("Training array shape differs from the manifest.")
    with train_path.open("rb") as stream:
        training_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    seen_pairs, origins, goals = training_pairs(blocks, graph, eos)
    incoming = incoming_edges(graph, seed=4136)
    steps = PREFIX_TURNS

    def eligible(pair):
        return pair[0] in origins and pair[1] in goals and pair not in seen_pairs

    def goal_trees(items, wanted, matched):
        by_goal = defaultdict(list)
        for route, visited in items:
            by_goal[route[1]].append((route, visited))
        result = []
        for goal, group in by_goal.items():
            distances, shortest = shortest_tree(incoming, goal, perturbed=False)
            perturbed = shortest_tree(incoming, goal, perturbed=True)[1] if matched else None
            for route, visited in group:
                origin = route[0]
                if not steps < distances.get(origin, float("inf")) <= 50:
                    continue
                if distances.get(visited[steps], float("inf")) > 50:
                    continue
                cases = {"random_walk" if matched else "external": route_case(route, visited, steps, distances)}
                if matched:
                    for name, tree in (("shortest_hops", shortest), ("perturbed_hops", perturbed)):
                        node, synthetic, nodes = origin, [origin, goal], [origin]
                        for _ in range(steps + 1):
                            turn = tree[node]
                            synthetic.append(turn)
                            node = graph[node][turn]
                            nodes.append(node)
                        cases[name] = route_case(synthetic, nodes, steps, distances)
                    if any(case["remaining_hops"] > 50 for case in cases.values()):
                        continue
                result.append({"origin": origin, "goal": goal, "cases": cases})
                if len(result) == wanted:
                    return result
        return result

    def unique_items(source, max_candidates):
        used = set()
        for route in source:
            pair = tuple(route[:2])
            if len(route) <= steps + 3 or pair in used or not eligible(pair):
                continue
            visited = trace_route(route, graph, eos)
            if visited is None or route[1] in visited[:steps + 1]:
                continue
            used.add(pair)
            yield route, visited
            if len(used) == max_candidates:
                return

    random_walks = islice(routes(cache, manifest["eval_shard"]), skip, None)
    matched = goal_trees(unique_items(random_walks, limit * 8), limit, matched=True)
    if len(matched) != limit:
        raise ValueError(f"Matched only {len(matched)} of {limit} requested pickup–drop-off pairs.")
    external = {}
    source_hashes = {}
    for name in ("shortest", "noisy"):
        path = public / f"{name}.txt"
        with path.open("rb") as stream:
            source_hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        with path.open() as stream:
            encoded = ([vocab.get(token, -1) for token in line.split()] for line in stream)
            external[name] = goal_trees(unique_items(encoded, limit * 3), limit, matched=False)
        if not external[name]:
            raise ValueError(f"No eligible published {name} routes.")
    return {
        "training_sha256": training_sha, "training_pairs": len(seen_pairs),
        "source_sha256": source_hashes, "random_walk_shard": manifest["eval_shard"],
        "random_walk_skip": skip, "prefix_turns": steps, "horizon": HORIZON,
        "matched": matched, "external": external,
    }


def greedy_rollouts(core, fabric, cases, graph, eos, batch_size, horizon, *, oracle=False, cached=False):
    results = []
    for start in range(0, len(cases), batch_size):
        batch = cases[start:start + batch_size]
        inputs = torch.tensor([case["prefix"] for case in batch], device=fabric.device)
        active = list(range(len(batch)))
        nodes = [case["node"] for case in batch]
        goals = [case["prefix"][1] for case in batch]
        reached = [a == b for a, b in zip(nodes, goals)]
        outcomes = [{"status": "timeout", "steps": horizon} for _ in batch]
        decoder = CachedRouteDecoder(core) if cached else None
        for step in range(1, horizon + 1):
            with fabric.autocast():
                if decoder is None:
                    logits = core(inputs)[:, -1]
                else:
                    logits = decoder.step(inputs if step == 1 else inputs[:, -1:])
            if oracle:
                choices = [list(graph[nodes[i]]) + ([eos] if nodes[i] == goals[i] else [])
                           for i in active]
                masked = torch.full_like(logits, -torch.inf)
                row, token = zip(*((j, token) for j, allowed in enumerate(choices)
                                   for token in allowed)) if any(choices) else ([], [])
                masked[list(row), list(token)] = logits[list(row), list(token)]
                predicted = masked.argmax(-1)
            else:
                predicted = logits.argmax(-1)
            live = []
            for position, (index, token) in enumerate(zip(active, predicted.tolist())):
                if oracle and not choices[position]:
                    outcomes[index] = {"status": "no_legal_action", "steps": step}
                elif token == eos and nodes[index] == goals[index]:
                    outcomes[index] = {"status": "success", "steps": step}
                elif token not in graph[nodes[index]] or token == eos:
                    status = "premature_eos" if token == eos else "illegal_token"
                    outcomes[index] = {"status": status, "steps": step}
                else:
                    nodes[index] = graph[nodes[index]][token]
                    reached[index] |= nodes[index] == goals[index]
                    live.append(position)
            if not live:
                break
            live_indices = torch.tensor(live, device=fabric.device)
            if decoder is not None and len(live) != len(active):
                decoder.restrict(live_indices)
            inputs = torch.cat((inputs[live_indices], predicted[live_indices, None]), dim=1)
            active = [active[position] for position in live]
        results.extend({**result, "reached": hit} for result, hit in zip(outcomes, reached))
    return results


def evaluate_cases(core, fabric, cases, graph, eos, batch_size, horizon, *, cached=False):
    rows = [(case["prefix"], case["node"]) for case in cases]
    logits, _ = prefix_outputs(core, fabric, rows, eos, batch_size)
    turns = sorted({turn for edges in graph.values() for turn in edges})
    illegal = illegal_scores(logits, [case["node"] for case in cases], graph, turns)
    predicted = logits.argmax(-1).tolist()
    rollouts = greedy_rollouts(core, fabric, cases, graph, eos, batch_size, horizon, cached=cached)
    return [
        {"illegal_mass_given_turn": mass, "top1_legal": token in graph[case["node"]],
         "reference_agreement": token == case["next_turn"], **rollout}
        for case, mass, token, rollout in zip(cases, illegal["illegal_mass_given_turn"], predicted, rollouts)
    ]


def summarize(rows):
    statuses = Counter(row["status"] for row in rows)
    return {"n": len(rows), "rollout_outcomes": dict(statuses),
            "strict_success_pct": 100 * statuses["success"] / len(rows),
            "ever_reached_pct": 100 * np.mean([row["reached"] for row in rows]),
            "top1_legal_pct": 100 * np.mean([row["top1_legal"] for row in rows]),
            "illegal_mass_given_turn_pct": np.mean([row["illegal_mass_given_turn"] for row in rows]),
            "reference_agreement_pct": 100 * np.mean([row["reference_agreement"] for row in rows])}


def paired_comparisons(records, cohorts):
    output = {}
    seeds = sorted({record["seed"] for record in records})
    lookup = {(record["seed"], record["arm"]): record["cases"] for record in records}
    pairs = len(cohorts["random_walk"])
    draws = np.random.default_rng(721).integers(pairs, size=(2000, pairs))
    for policy in POLICIES[1:]:
        matched_nodes = [left["node"] == right["node"] and left["prefix"] != right["prefix"]
                         for left, right in zip(cohorts["random_walk"], cohorts[policy])]
        comparisons = {"matched_current_node_different_prefix": sum(matched_nodes)}
        for key, fn in {
            "illegal_mass_given_turn_pp": lambda row: row["illegal_mass_given_turn"],
            "strict_success_pp": lambda row: 100 * (row["status"] == "success"),
        }.items():
            differences = []
            for seed in seeds:
                shifts = []
                for arm in ("gpt", "nextlat"):
                    rows = lookup[seed, arm]
                    shifts.append(np.array([fn(shifted) - fn(control) for shifted, control in
                                            zip(rows[policy], rows["random_walk"])]))
                differences.append(shifts[1] - shifts[0])
            average = np.mean(differences, axis=0)
            comparisons[key] = {
                "nextlat_minus_ntp_change_from_random_walk": np.mean(average),
                "by_seed": np.mean(differences, axis=1).tolist(),
                "route_bootstrap_95_pct_fixed_seeds": np.quantile(average[draws].mean(1), [0.025, 0.975]).tolist(),
            }
        output[policy] = comparisons
    return {"seed_order": seeds, "policies": output}


def route_cohorts(inputs):
    cohorts = {name: [row["cases"][name] for row in inputs["matched"]] for name in POLICIES}
    cohorts.update({f"published_{name}": [row["cases"]["external"] for row in rows]
                    for name, rows in inputs["external"].items()})
    return cohorts


@torch.inference_mode()
def run(args):
    data, cache = args.root / "data", args.root / "cache"
    out = args.root / args.output
    out.mkdir(parents=True, exist_ok=True)
    inputs_path = out / "inputs.json"
    inputs = build_inputs(data, cache, args.public, args.pairs, args.skip)
    digest = input_digest(inputs)
    if inputs_path.exists() and input_digest(json.loads(inputs_path.read_text())) != digest:
        raise ValueError("This output directory contains a different test set.")
    write_json(inputs_path, inputs)
    print("ROUTE_GENERALIZATION_INPUTS", json.dumps({"sha256": digest, "matched": len(inputs["matched"]),
          "external": {name: len(rows) for name, rows in inputs["external"].items()}}), flush=True)
    manifest = json.loads((data / "manifest.json").read_text())
    eos = manifest["eos"]
    _, graph = graph_data(cache)
    evaluation_hash = hashlib.sha256((data / "evaluation.json").read_bytes()).hexdigest()
    commit = verify_upstream()
    cohorts = route_cohorts(inputs)
    report, records = [], []
    for seed in args.seeds:
        for arm in ("gpt", "nextlat"):
            path = out / f"seed-{seed}-{arm}.json"
            if path.exists():
                record = json.loads(path.read_text())
                if record["inputs_sha256"] != digest or (record["seed"], record["arm"]) != (seed, arm):
                    raise ValueError("Saved result does not match the requested frozen evaluation.")
            else:
                model, fabric, settings, _ = load_checkpoint(args.root / f"seed-{seed}" / arm,
                                                              manifest, evaluation_hash, commit)
                if (settings["seed"], settings["algorithm"]) != (seed, arm):
                    raise ValueError("Unexpected frozen checkpoint identity.")
                core = model.model.module
                rows = {name: evaluate_cases(core, fabric, cases, graph, eos, args.batch_size, HORIZON)
                        for name, cases in cohorts.items()}
                record = {"seed": seed, "arm": arm, "step": settings["steps"], "inputs_sha256": digest,
                          "metrics": {name: summarize(values) for name, values in rows.items()},
                          "cases": rows}
                write_json(path, record)
                del core, model, fabric
            row = {key: value for key, value in record.items() if key != "cases"}
            report.append(row)
            records.append(record)
            print("ROUTE_GENERALIZATION_RESULT", json.dumps(row), flush=True)
    write_json(out / "summary.json", {
        "inputs_sha256": digest, "results": report, "paired": paired_comparisons(records, cohorts),
        "cohorts": {name: {"n": len(cases),
                            "mean_remaining_hops": np.mean([case["remaining_hops"] for case in cases])}
                    for name, cases in cohorts.items()},
    })
    print("ROUTE_GENERALIZATION_COMPLETE", out / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--output", default="route-generalization")
    parser.add_argument("--pairs", type=int, default=1000)
    parser.add_argument("--skip", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1234, 1235, 1236])
    args = parser.parse_args()
    if min(args.pairs, args.batch_size) < 1 or args.skip < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive counts, a nonnegative shard offset, and distinct seeds.")
    run(args)


if __name__ == "__main__":
    main()
