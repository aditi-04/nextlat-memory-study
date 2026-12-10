"""Prepare a fixed slice of the public NextLat Manhattan random walks."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle
import random
import shutil
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq

REVISION = "0de5c8e097ad84d25b181ed6465d007a3583d78c"
URL = f"https://huggingface.co/datasets/JaydenTeoh/manhattan/resolve/{REVISION}"
SHARDS = [362, 180, 37, 74, 111, 148, 222, 259, 296, 333]
BLOCK = 256


def cached(root, name):
    path = root / Path(name).name
    if not path.exists():
        partial = path.with_suffix(path.suffix + ".partial")
        with urlopen(f"{URL}/{name}", timeout=120) as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target)
        partial.replace(path)
    return path


def graph_data(root):
    meta = json.loads(cached(root, "tokenizer_meta.json").read_text())
    vocab = meta["word_to_id"]
    with cached(root, "node_and_direction_to_neighbor.pkl").open("rb") as source:
        edges = pickle.load(source)
    with cached(root, "valid_turns.pkl").open("rb") as source:
        turns = pickle.load(source)
    node_ids = dict(vocab)
    for node in sorted(set(turns) | set(edges.values())):
        node_ids.setdefault(str(node), len(node_ids))
    graph = {
        node_ids[str(node)]: {vocab[turn]: node_ids[str(edges[node, turn])] for turn in options}
        for node, options in turns.items()
    }
    for node in set(edges.values()):
        graph.setdefault(node_ids[str(node)], {})
    return meta, graph


def routes(root, shard):
    name = f"train/train-{shard:05d}-of-00363.parquet"
    for batch in pq.ParquetFile(cached(root, name)).iter_batches(columns=["input_ids"]):
        yield from batch.column(0).to_pylist()


def trace(route, graph, eos):
    assert route[-1] == eos and eos not in route[:-1], "Unexpected end token"
    node, goal = route[:2]
    nodes = [node]
    for turn in route[2:-1]:
        node = graph[node][turn]
        nodes.append(node)
    assert node == goal, "Route does not end at its stated destination"
    return nodes


def distinct_suffix(graph, first, second, goal, horizon=3):
    """A legal suffix from first that is illegal from second after a shared turn."""
    frontier = [(first, second, ())]
    for _ in range(horizon):
        next_frontier = []
        for a, b, prefix in frontier:
            if a == goal or b == goal:
                continue
            a_turns, b_turns = graph[a], graph[b]
            for turn, new_a in a_turns.items():
                if turn in b_turns:
                    next_frontier.append((new_a, b_turns[turn], (*prefix, turn)))
                elif prefix:
                    return (*prefix, turn)
        frontier = next_frontier
    return None


def make_pairs(rows, graph, eos, count):
    rng = random.Random(4972)
    buckets = defaultdict(dict)
    for row in rows:
        nodes = trace(row, graph, eos)
        moves = range(6, max(6, min(50, len(nodes) - 1)))
        for move in rng.sample(moves, k=min(5, len(moves))):
            if row[1] in nodes[:move + 1]:
                continue
            prefix = tuple(row[:move + 2])
            key = (row[1], len(prefix), prefix[-1])
            buckets[key][prefix] = nodes[move]
    groups = list(buckets.values())
    rng.shuffle(groups)
    same, different = [], []
    for group in groups:
        if len(group) < 2:
            continue
        prefixes = list(group)
        rng.shuffle(prefixes)
        for left, right in zip(prefixes[::2], prefixes[1::2]):
            a, b = group[left], group[right]
            if a == b and len(same) < count:
                same.append({"left": left, "right": right, "left_node": a, "right_node": b})
            elif a != b and len(different) < count:
                left_suffix = distinct_suffix(graph, a, b, left[1])
                right_suffix = distinct_suffix(graph, b, a, left[1])
                if left_suffix and right_suffix:
                    different.append({"left": left, "right": right, "left_node": a, "right_node": b,
                                      "left_suffix": left_suffix, "right_suffix": right_suffix})
        if min(len(same), len(different)) >= count:
            break
    if min(len(same), len(different)) < count:
        raise ValueError(f"Insufficient matched pairs: {len(same)} equivalent, {len(different)} distinct")
    return same, different


def write_json(path, payload):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(payload, indent=2) + "\n")
    pending.replace(path)


def prepare(cache, out, n_train, n_pairs):
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    manifest = {"revision": REVISION, "train_routes": n_train, "pairs_per_type": n_pairs,
                "eval_shard": SHARDS[0], "block_size": BLOCK}
    done = out / "manifest.json"
    if done.exists():
        recorded = json.loads(done.read_text())
        if any(recorded[key] != value for key, value in manifest.items()):
            raise ValueError("Prepared data configuration differs. Use a new output directory.")
        print("MANHATTAN_DATA_REUSED", recorded, flush=True)
        return

    meta, graph = graph_data(cache)
    eos = meta["eos_token_id"]
    seen = set()
    evaluation, candidates = [], []
    for row in routes(cache, SHARDS[0]):
        key = tuple(row)
        if key not in seen:
            seen.add(key)
            if len(evaluation) < 512:
                trace(row, graph, eos)
                evaluation.append(row)
            else:
                candidates.append(row)
        if len(candidates) == 35_000:
            break
    same, different = make_pairs(candidates, graph, eos, n_pairs)
    print(f"MANHATTAN_PAIRS_VERIFIED equivalent={len(same)} distinct={len(different)}", flush=True)

    # Draw from separated shards, reserving the evaluation shard and its exact routes.
    n_shards = min(len(SHARDS) - 1, max(1, (n_train + 139_999) // 140_000))
    selected = SHARDS[1:n_shards + 1]
    train_seen = 0
    blocks, buffer = [], []
    for index, shard in enumerate(selected):
        quota = (n_train - train_seen) // (len(selected) - index)
        taken = 0
        for row in routes(cache, shard):
            if tuple(row) in seen:
                continue
            assert row[-1] == eos and 3 <= len(row) <= BLOCK
            # Mirrors upstream packing: each block begins on a route boundary.
            buffer.extend(row)
            if len(buffer) >= BLOCK:
                blocks.append(buffer[:BLOCK])
                buffer.clear()
            taken += 1
            train_seen += 1
            if taken == quota:
                break
        if taken != quota:
            raise ValueError(f"Shard {shard} yielded {taken} routes, expected {quota}")
    assert train_seen == n_train and blocks
    np.save(out / "train.npy", np.asarray(blocks, dtype=np.uint16))
    write_json(out / "evaluation.json", {"same": same, "different": different, "routes": evaluation})
    write_json(done, {**manifest, "train_shards": selected, "blocks": len(blocks),
                      "vocab_size": len(meta["word_to_id"]), "eos": eos})
    print(f"MANHATTAN_DATA_READY routes={train_seen} blocks={len(blocks)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--train-routes", type=int, default=1_000_000)
    parser.add_argument("--pairs", type=int, default=100)
    args = parser.parse_args()
    if args.train_routes < 100 or args.pairs < 1:
        parser.error("Use at least 100 training routes and at least one evaluation pair.")
    prepare(args.cache, args.out, args.train_routes, args.pairs)
