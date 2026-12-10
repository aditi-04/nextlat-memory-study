"""Measure final-layer effective rank and controlled continuation accuracy."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from manhattan.data import graph_data, routes, trace, write_json
from manhattan.diagnostics import follow_turns, load_checkpoint, verify_pairs, verify_upstream
from manhattan.train import prediction_states


LENGTHS = (2, 3, 4)


def rank_blocks(cache, manifest, graph, count):
    """Pack the same leading unique held-out routes excluded from training."""
    seen = set()
    blocks, buffer = [], []
    for route in routes(cache, manifest["eval_shard"]):
        key = tuple(route)
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > 35_512:
            break
        trace(route, graph, manifest["eos"])
        buffer.extend(route)
        if len(buffer) >= manifest["block_size"]:
            blocks.append(buffer[:manifest["block_size"]])
            buffer.clear()
            if len(blocks) == count:
                return np.array(blocks, dtype="<u2"), len(seen)
    raise ValueError("Too few reserved routes for the effective-rank blocks.")


def suffix_at_length(graph, a, b, goal, length, visited):
    if a == b or a == goal or b == goal:
        return None
    for turn, next_a in sorted(graph[a].items()):
        if length == 1:
            if turn not in graph[b]:
                return (turn,)
        elif turn in graph[b]:
            next_pair = (next_a, graph[b][turn])
            if next_pair not in visited:
                rest = suffix_at_length(graph, *next_pair, goal, length - 1, visited | {next_pair})
                if rest is not None:
                    return (turn, *rest)
    return None


def matched_cases(pairs, graph, eos):
    by_length = {length: [] for length in LENGTHS}
    for pair_id, pair in enumerate(pairs):
        a, b = pair["left_node"], pair["right_node"]
        goal = pair["left"][1]
        for length in LENGTHS:
            left = suffix_at_length(graph, a, b, goal, length, {(a, b)})
            right = suffix_at_length(graph, b, a, goal, length, {(b, a)})
            if left is None or right is None:
                continue
            for target, other, suffix in ((a, b, left), (b, a, right)):
                if (
                    follow_turns(graph, target, goal, eos, suffix)[1] is not None
                    or follow_turns(graph, other, goal, eos, suffix)[1] != length - 1
                ):
                    raise ValueError(f"Invalid continuation for pair {pair_id} at length {length}.")
            by_length[length].append({
                "pair_id": pair_id, "left": pair["left"], "right": pair["right"],
                "left_suffix": left, "right_suffix": right,
            })
    common = set.intersection(*({case["pair_id"] for case in cases} for cases in by_length.values()))
    if not common:
        raise ValueError("No pairs support both directions at all tested lengths.")
    return by_length, common


def effective_rank(core, fabric, blocks, batch_size):
    states = []
    for start in range(0, len(blocks), batch_size):
        batch = torch.as_tensor(blocks[start:start + batch_size].astype(np.int64), device=fabric.device)
        with fabric.autocast():
            last_layer = prediction_states(core, batch)
        states.append(last_layer.flatten(0, 1).float())
    singular_values = torch.linalg.svdvals(torch.cat(states)).double()
    singular_values = singular_values[singular_values >= 1e-12]
    weights = singular_values / singular_values.sum()
    rank = torch.exp(-torch.sum(weights * weights.log()))
    if weights.numel() == 0 or not rank.isfinite():
        raise ValueError("The hidden state matrix has an invalid singular value spectrum.")
    return float(rank)


def score_cases(core, fabric, cases, eos, batch_size):
    records = []
    for start in range(0, len(cases), batch_size):
        group = cases[start:start + batch_size]
        inputs, labels = [], []
        for case in group:
            left, right = case["left"], case["right"]
            for first, other, suffix in ((left, right, case["left_suffix"]),
                                         (right, left, case["right_suffix"])):
                inputs.extend(([*first, *suffix[:-1]], [*other, *suffix[:-1]]))
                labels.extend((suffix, suffix))
        ends = [len(sequence) for sequence in inputs]
        width = max(ends)
        batch = torch.tensor([x + [eos] * (width - len(x)) for x in inputs], device=fabric.device)
        targets = torch.tensor(labels, device=fabric.device)
        positions = torch.tensor(ends, device=fabric.device)[:, None] - targets.shape[1]
        positions = positions + torch.arange(targets.shape[1], device=fabric.device)
        with fabric.autocast():
            all_logits = core(batch)
        logits = all_logits[torch.arange(len(inputs), device=fabric.device)[:, None], positions].float()
        scores = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        deltas = scores[::2] - scores[1::2]
        final = deltas[:, -1].reshape(-1, 2).tolist()
        joint = deltas.sum(-1).reshape(-1, 2).tolist()
        records.extend({"pair_id": case["pair_id"], "final_turn_margins": f, "joint_margins": j}
                       for case, f, j in zip(group, final, joint))
    return records


def accuracy(records):
    def accuracy_for(key):
        values = np.array([record[key] for record in records])
        return float(np.mean((values > 0) + 0.5 * (values == 0)))

    return {
        "pairs": len(records),
        "final_turn_accuracy": accuracy_for("final_turn_margins"),
        "joint_accuracy": accuracy_for("joint_margins"),
    }


@torch.inference_mode()
def run_evaluation(root, data, cache, out, seeds, batch_size, block_count):
    manifest = json.loads((data / "manifest.json").read_text())
    raw = (data / "evaluation.json").read_bytes()
    evaluation_sha = hashlib.sha256(raw).hexdigest()
    evaluation = json.loads(raw)
    _, graph = graph_data(cache)
    eos = manifest["eos"]
    verify_pairs(evaluation, graph, eos)
    cases, common = matched_cases(evaluation["different"], graph, eos)
    packed, route_count = rank_blocks(cache, manifest, graph, block_count)
    provenance = {
        "evaluation_sha256": evaluation_sha,
        "rank_input_shape": list(packed.shape),
        "rank_input_sha256": hashlib.sha256(packed.tobytes()).hexdigest(),
        "rank_heldout_routes_read": route_count,
        "balanced_pair_count": len(common),
        "eligible_pairs_by_shared_turns": {length - 1: len(cases[length]) for length in LENGTHS},
    }
    print("COMPRESSION_INPUTS", json.dumps(provenance), flush=True)
    commit = verify_upstream()
    out.mkdir(parents=True, exist_ok=True)
    all_results = []
    for seed in seeds:
        for arm in ("gpt", "nextlat"):
            run = root / f"seed-{seed}" / arm
            model, fabric, settings, _ = load_checkpoint(run, manifest, evaluation_sha, commit)
            if (settings["seed"], settings["algorithm"]) != (seed, arm):
                raise ValueError(f"Checkpoint identity differs from {run}.")
            core = model.model.module
            rank = effective_rank(core, fabric, packed, batch_size)
            summary_by_length, details = {}, {}
            for length in LENGTHS:
                scored = score_cases(core, fabric, cases[length], eos, batch_size)
                details[length - 1] = scored
                summary_by_length[length - 1] = {
                    "balanced": accuracy([row for row in scored if row["pair_id"] in common]),
                    "all_eligible": accuracy(scored),
                }
            row = {"seed": seed, "arm": arm, "step": settings["steps"],
                   "device": str(fabric.device), "effective_rank": rank,
                   "continuations_by_shared_turns": summary_by_length}
            write_json(out / f"seed-{seed}-{arm}.json", {
                **provenance, **row, "pair_scores": details,
            })
            print("COMPRESSION_RESULT", json.dumps(row), flush=True)
            all_results.append(row)
            del core, model, fabric
    write_json(out / "summary.json", {**provenance, "results": all_results})
    print("COMPRESSION_COMPLETE", out / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rank-blocks", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args.rank_blocks <= 0 or args.batch_size <= 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive evaluation sizes and unique training seeds.")
    run_evaluation(args.root, args.data, args.cache, args.out, args.seeds,
                   args.batch_size, args.rank_blocks)


if __name__ == "__main__":
    main()
