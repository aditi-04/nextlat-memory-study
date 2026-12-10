"""Select matched continuation cases and route-prefix probe splits from held-out routes."""
from collections import defaultdict
from itertools import combinations
import random

from manhattan.compression import LENGTHS, matched_cases, suffix_at_length
from manhattan.data import routes, trace


RESERVED_ROUTES = 35_512


def collect_prefixes(cache, manifest, evaluation, graph):
    rng = random.Random(8469)
    used = {
        tuple(pair[side])
        for kind in ("same", "different")
        for pair in evaluation[kind]
        for side in ("left", "right")
    }
    seen = set()
    prefixes = []
    for row in routes(cache, manifest["eval_shard"]):
        key = tuple(row)
        if key in seen:
            continue
        seen.add(key)
        # These exact routes were excluded before any of the six models trained.
        if len(seen) > RESERVED_ROUTES:
            break
        if len(seen) <= 512:
            continue
        nodes = trace(row, graph, manifest["eos"])
        goal = row[1]
        eligible = range(6, min(50, nodes.index(goal)))
        for move in rng.sample(eligible, min(8, len(eligible))):
            prefix = tuple(row[:move + 2])
            if prefix in used:
                continue
            used.add(prefix)
            prefixes.append((prefix, nodes[move], len(seen)))
    return prefixes


def continuation_pairs(prefixes, graph, target):
    rng = random.Random(7429)
    buckets = defaultdict(list)
    for prefix, node, route_id in prefixes:
        buckets[(prefix[1], len(prefix), prefix[-1])].append((prefix, node, route_id))
    groups = list(buckets.values())
    rng.shuffle(groups)
    pairs = []
    endpoints, route_ids = set(), set()
    for group in groups:
        # Bound work per bucket while sampling across the full reserved route pool.
        sampled = rng.sample(group, min(12, len(group)))
        for (left, a, left_id), (right, b, right_id) in combinations(sampled, 2):
            if (
                a == b or a in endpoints or b in endpoints or left_id == right_id
                or left_id in route_ids or right_id in route_ids
            ):
                continue
            goal = left[1]
            if all(suffix_at_length(graph, x, y, goal, length, {(x, y)}) is not None
                   for x, y in ((a, b), (b, a)) for length in LENGTHS):
                pairs.append({"left": left, "right": right, "left_node": a, "right_node": b})
                endpoints.update((a, b))
                route_ids.update((left_id, right_id))
                if len(pairs) == target:
                    return pairs
    return pairs


def probe_examples(prefixes, graph, class_limit, train_per_class, test_per_class):
    rng = random.Random(4429)
    origins = sorted(graph)
    rng.shuffle(origins)
    test_origins = set(origins[:len(origins) // 5])
    train_by_class, test_by_class = defaultdict(list), defaultdict(list)
    for prefix, node, route_id in prefixes:
        if node == prefix[0]:
            continue
        split = test_by_class if prefix[0] in test_origins else train_by_class
        split[node].append((prefix, route_id))

    # Keep one example per route within each class and split.
    for split in (train_by_class, test_by_class):
        for node, examples in split.items():
            rng.shuffle(examples)
            split[node] = list(dict((route_id, prefix) for prefix, route_id in examples).values())

    classes = sorted(
        node for node in train_by_class if len(train_by_class[node]) >= train_per_class
        and len(test_by_class[node]) >= test_per_class
    )
    rng.shuffle(classes)
    classes = sorted(classes[:class_limit])
    train = [
        (prefix, label) for label, node in enumerate(classes)
        for prefix in train_by_class[node][:train_per_class]
    ]
    test = [
        (prefix, label) for label, node in enumerate(classes)
        for prefix in test_by_class[node][:test_per_class]
    ]
    return classes, train, test


def make_inputs(cache, manifest, evaluation, graph, pair_limit, class_limit,
                train_per_class, test_per_class):
    prefixes = collect_prefixes(cache, manifest, evaluation, graph)
    pairs = continuation_pairs(prefixes, graph, pair_limit)
    cases, common = matched_cases(pairs, graph, manifest["eos"])
    if len(common) != len(pairs):
        raise ValueError("Every selected pair must support all continuation lengths.")
    classes, train, test = probe_examples(
        prefixes, graph, class_limit, train_per_class, test_per_class
    )
    if len(classes) < 2 or {prefix[0] for prefix, _ in train} & {prefix[0] for prefix, _ in test}:
        raise ValueError("The probe needs at least two classes and disjoint train/test origins.")
    return {"pairs": pairs, "cases": cases, "classes": classes, "train": train, "test": test}
