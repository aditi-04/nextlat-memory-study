"""Select repeated-destination route pairs using graph information alone."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import islice
import json
from pathlib import Path
import random

from manhattan.data import graph_data, routes, trace, write_json


def select(cache, raw, out):
    manifest = json.loads((raw / "data/manifest.json").read_text())
    archived = json.loads((raw / "data/evaluation.json").read_text())
    _, graph = graph_data(cache)
    shard, eos = manifest["eval_shard"], manifest["eos"]
    if shard in manifest["train_shards"]:
        raise ValueError("The requested shard was used to train the models.")
    excluded = {tuple(p[side]) for p in archived["same"] for side in ("left", "right")}
    scan_limit, target_goals, pairs_each = 120000, 48, 6
    rng = random.Random(82741)
    buckets = defaultdict(dict)
    for index, trip in enumerate(islice(routes(cache, shard), scan_limit)):
        nodes = trace(trip, graph, eos)
        pos = list(range(6, min(50, len(nodes) - 1)))
        for i in rng.sample(pos, min(5, len(pos))):
            if trip[1] in nodes[:i+1]:
                continue
            prefix = tuple(trip[:i+2])
            if prefix not in excluded:
                # Equal destination, prefix length, incoming token and true current node.
                buckets[trip[1], i, prefix[-1], nodes[i]].setdefault(prefix, index)
    candidates = defaultdict(list)
    for (goal, length, turn, node), pool in sorted(buckets.items()):
        if len(pool) < 2:
            continue
        prefixes = list(pool)
        rng.shuffle(prefixes)
        for left, right in zip(prefixes[::2], prefixes[1::2]):
            if pool[left] != pool[right]:
                candidates[goal].append((left, right, node, pool[left], pool[right]))
    available = sorted(candidates)
    rng.shuffle(available)
    selected, used = [], set()
    for goal in available:
        group = candidates[goal]
        rng.shuffle(group)
        candidate, indices = [], set()
        for left, right, node, a, b in group:
            if a in used or b in used or a in indices or b in indices:
                continue
            candidate.append({"left": left, "right": right, "left_node": node, "right_node": node,
                              "source_rows": [a, b]})
            indices.update((a,b))
            if len(candidate) == pairs_each:
                selected.extend(candidate)
                used |= indices
                break
        if len(selected) == pairs_each * target_goals:
            break
    if len(selected) < pairs_each * 20:
        raise ValueError(f"Only {len(selected) // pairs_each} destinations with {pairs_each} nonoverlapping pairs.")
    write_json(out, {"same": selected, "protocol": {"eval_shard": shard, "scan_limit": scan_limit,
                "pair_seed": 82741, "destinations": len(selected) // pairs_each, "maximum_destinations": target_goals,
                "pairs_per_destination": pairs_each,
                "excluded_archived_prefixes": len(excluded)}})
    print("REPEATED_PAIR_SET", len(selected), len(used))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    select(a.cache, a.raw, a.out)
