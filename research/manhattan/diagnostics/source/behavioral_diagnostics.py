"""Analyze archived Manhattan suffixes and matched route pairs."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

CFG = json.loads(Path(__file__).with_name("diagnostic_protocol.json").read_text())
SEEDS = CFG["seeds"]
ARMS = CFG["conditions"]
NBOOT = CFG["bootstrap_replicates"]
KS = CFG["k_values"]
THRESHOLDS = CFG["suffix_thresholds"]
PRIMARY = CFG["primary_suffix_threshold"]


def load(path):
    return json.loads(path.read_text())


def csv_out(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def safe_mean(x, axis=None):
    x = np.asarray(x, dtype=float)
    n = np.isfinite(x).sum(axis=axis)
    return np.divide(np.nansum(x, axis=axis), n, out=np.full(np.shape(n), np.nan),
                     where=n > 0)


def interval(draws):
    draws = np.asarray(draws)
    finite = draws[np.isfinite(draws)]
    return np.quantile(finite, [.025, .975]).tolist() if len(finite) else [None, None]


def geometry_features(pairs, graph):
    incoming = defaultdict(lambda: defaultdict(set))
    for start, moves in graph.items():
        for token, stop in moves.items():
            incoming[stop][token].add(start)
    metadata = []
    for i, d in enumerate(pairs):
        left, right = d["left"], d["right"]
        assert left != right and len(left) == len(right)
        assert left[1] == right[1] and left[-1] == right[-1]
        assert d["left_node"] == d["right_node"]
        approaches = []
        for prefix in (left, right):
            node = prefix[0]
            for token in prefix[2:-1]:
                node = graph[node][token]
            assert graph[node][prefix[-1]] == d["left_node"]
            approaches.append(node)
        metadata.append({"pair": i, "intersection": d["left_node"], "goal": left[1],
                         "incoming_token": left[-1], "same_incoming_edge": int(approaches[0] == approaches[1]),
                         "incoming_predecessors": len(incoming[d["left_node"]][left[-1]]),
                         "prefix_turns": len(left) - 2})
    return metadata


def archived_data(raw, graph):
    source = raw / "data/evaluation.json"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    metadata = geometry_features(load(source)["same"], graph)
    examples = np.empty((len(SEEDS), len(ARMS), len(metadata), 2))
    suffixes, rows = [], []
    for i, seed in enumerate(SEEDS):
        seed_suffixes = []
        for j, arm in enumerate(ARMS):
            doc = load(raw / f"seed-{seed}" / arm / "diagnostics.json")
            assert (doc["seed"], doc["algorithm"], doc["step"], doc["evaluation_sha256"]) == (
                seed, arm, CFG["steps"], digest)
            arm_suffixes = []
            for k, item in enumerate(doc["same"]):
                assert item["pair"] == k
                dist, js = item["cosine_distance"], item["next_token_js"]
                examples[i, j, k] = [dist, js]
                rows.append({"seed": seed, "arm": arm, **metadata[k], "cosine": dist, "js_nats": js})
                samples = item["samples"]
                assert len(samples) == CFG["primary_suffix_count"]
                for s in samples:
                    assert (s["min_alternate_probability"] > PRIMARY) == (s["first_below_threshold"] is None)
                    assert bool(s["ended"]) == (s["tokens"][-1] == 1)
                arm_suffixes.append(samples)
            primary = np.mean([all(s["first_below_threshold"] is None for s in pair)
                               for pair in arm_suffixes])
            assert np.isclose(primary, doc["metrics"]["sequence_compression_precision"])
            seed_suffixes.append(arm_suffixes)
        suffixes.append(seed_suffixes)
    return metadata, examples, suffixes, rows, digest


def balanced_indices(two, rng, edges):
    """Equalize suffix length-bin and EOS counts within each seed and route pair."""
    strata = []
    for samples in two:
        groups = defaultdict(list)
        for idx, sample in enumerate(samples):
            length = len(sample["tokens"])
            band = int(np.searchsorted(edges, length))
            groups[band, sample["ended"]].append(idx)
        strata.append(groups)
    result = [[], []]
    for key in sorted(strata[0].keys() & strata[1].keys()):
        n = min(len(group[key]) for group in strata)
        for j, group in enumerate(strata):
            result[j].extend(rng.permutation(group[key])[:n].tolist())
    return result


def prob_all(m, n, k):
    if n < k:
        return np.nan
    return math.comb(m, k) / math.comb(n, k) if m >= k else 0.0


def suffix_metrics(suffixes, pair_count):
    dims = len(SEEDS), 2, pair_count
    panels = defaultdict(lambda: np.full(dims, np.nan))
    lengths = defaultdict(lambda: np.full(dims, np.nan))
    raw_rows = []
    rng = np.random.default_rng(CFG["balancing_seed"])
    edges = np.asarray(CFG["suffix_length_upper_bounds"])
    for i, seed in enumerate(suffixes):
        for p in range(pair_count):
            two = [seed[j][p] for j in range(2)]
            balance = balanced_indices(two, rng, edges)
            for j, samples in enumerate(two):
                minimum = np.array([s["min_alternate_probability"] for s in samples])
                length = np.array([len(s["tokens"]) for s in samples])
                failure = np.array([s["first_below_threshold"] if s["first_below_threshold"] is not None
                                    else 101 for s in samples])
                for sid, s in enumerate(samples):
                    raw_rows.append({"seed": SEEDS[i], "arm": ARMS[j], "pair": p, "suffix_id": sid,
                                     "length_including_eos": length[sid], "ended": s["ended"],
                                     "min_alternate_probability": minimum[sid],
                                     "first_below_0_01": s["first_below_threshold"],
                                     "included_in_length_balance": sid in balance[j]})
                for protocol, ii in (("archived_full_suffix", np.arange(len(samples))),
                                     ("length_bin_and_eos_matched", balance[j])):
                    values = minimum[ii]
                    for k in KS:
                        use = len(values) >= k
                        if use:
                            lengths[protocol, k][i, j, p] = length[ii].mean()
                        for t in THRESHOLDS:
                            panels[protocol, t, k][i, j, p] = prob_all(
                                int(np.count_nonzero(values > t)), len(values), k)
                for h in CFG["fixed_token_horizons"]:
                    # Keep only route pairs where both models have a suffix long enough.
                    if all(any(len(s["tokens"]) >= h for s in group) for group in two):
                        panels[f"fixed_first_{h}_tokens", PRIMARY, 1][i, j, p] = np.mean(failure[length >= h] >= h)
                for band, upper in enumerate(edges):
                    lower = int(edges[band - 1]) + 1 if band else 1
                    if all(any(lower <= len(s["tokens"]) <= upper for s in group) for group in two):
                        keep = (length >= lower) & (length <= upper)
                        panels[f"observed_length_{lower}_{upper}", PRIMARY, 1][i, j, p] = np.mean(
                            minimum[keep] > PRIMARY)
    return panels, lengths, raw_rows


def contrast_rows(values, draws, keys):
    """Paired resampling uses the same pair IDs across objectives and training seeds."""
    effects = values[:, 1] - values[:, 0]
    arms = safe_mean(values, axis=-1)
    est = safe_mean(effects, axis=-1)
    boot = np.stack([safe_mean(e[draws], axis=-1) for e in effects], axis=0)
    rows = []
    labels = list(SEEDS) + ["mean"]
    for i, seed in enumerate(labels):
        pooled = i == len(SEEDS)
        b = safe_mean(boot, axis=0) if pooled else boot[i]
        a = safe_mean(arms, axis=0) if pooled else arms[i]
        mean = safe_mean(est).item() if pooled else est[i]
        computable = np.isfinite(est)
        rows.append({**keys, "seed": seed, "ntp": a[0], "nextlat": a[1],
                     "nextlat_minus_ntp": mean, "ci95_low": interval(b)[0], "ci95_high": interval(b)[1],
                     "valid_pairs": int(np.isfinite(effects).sum()) if pooled else int(np.isfinite(effects[i]).sum()),
                     "seed_sd_of_delta": float(np.std(est[computable], ddof=1)) if pooled and computable.sum()>1 else None})
    return rows


def group_center(x, groups):
    _, g = np.unique(groups, return_inverse=True)
    sizes = np.bincount(g)
    totals = np.zeros((len(sizes), x.shape[1]))
    np.add.at(totals, g, x)
    return x - totals[g] / sizes[g, None]


def pair_correlations(x, dest, controls):
    # Standard partial Spearman: rank outcomes, regress on destination fixed
    # effects, direction indicators, same incoming edge and ranked prefix length.
    ranks = rankdata(x, axis=0)
    other = group_center(np.column_stack([controls[:, :-1], rankdata(controls[:, -1])]), dest)
    within = group_center(ranks, dest)
    beta, _, rank, _ = np.linalg.lstsq(other, within, rcond=None)
    resid = within - other @ beta
    residual_df = len(x) - len(np.unique(dest)) - rank

    def correlate(v):
        v = v - v.mean(axis=0, keepdims=True)
        a, b = v[:, ::2], v[:, 1::2]
        denominator = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
        return np.divide(np.sum(a*b, axis=0), denominator, where=denominator>0,
                         out=np.full(3, np.nan))
    # Nearly saturated designs cannot support a meaningful adjusted correlation.
    adjusted = correlate(resid) if residual_df >= 10 else np.full(3, np.nan)
    return np.stack([correlate(ranks), adjusted]), residual_df


def geometry_metrics(meta, measurements, draws):
    vals = np.concatenate((measurements[:, 0], measurements[:, 1],
                           measurements[:, 1] - measurements[:, 0]), axis=-1)
    destination = np.array([m["goal"] for m in meta])
    incoming = np.array([m["incoming_token"] for m in meta])
    controls = np.column_stack([incoming[:, None] == np.unique(incoming)[None, 1:],
                               [m["same_incoming_edge"] for m in meta],
                               [m["prefix_turns"] for m in meta]])
    points, samples, dfs = [], [], []
    for v in vals:
        point, df = pair_correlations(v, destination, controls)
        points.append(point)
        dfs.append(df)
        samples.append([pair_correlations(v[ii], destination[ii], controls[ii])[0] for ii in draws])
    points, samples = np.asarray(points), np.asarray(samples)
    entries = []
    for i, adjustment in enumerate(("unadjusted", "partial")):
        for j, name in enumerate(("gpt", "nextlat", "paired_deltas", "nextlat_minus_ntp_rho")):
            value = points[:, i, j] if j < 3 else points[:, i, 1] - points[:, i, 0]
            b = samples[:, :, i, j] if j < 3 else samples[:, :, i, 1] - samples[:, :, i, 0]
            for k, seed in enumerate(list(SEEDS)+["mean"]):
                pooled = k == len(SEEDS)
                lo, hi = interval(safe_mean(b, axis=0) if pooled else b[k])
                entries.append({"seed": seed, "adjustment": adjustment, "comparison": name,
                                "spearman": safe_mean(value).item() if pooled else value[k],
                                "ci95_low": lo, "ci95_high": hi, "pairs": len(meta),
                                "destination_count": len(np.unique(destination)),
                                "partial_residual_df": min(dfs) if pooled else dfs[k],
                                "seed_sd": np.std(value[np.isfinite(value)], ddof=1)
                                if pooled and np.isfinite(value).sum() > 1 else None})
    return entries


def get_graph(path):
    raw = load(path)
    return {int(k): {int(a): int(b) for a,b in v.items()} for k,v in raw.items()}


def main(raw, graph, out):
    meta, geom, samples, geometry_rows, digest = archived_data(raw, get_graph(graph))
    n = len(meta)
    draws = np.random.default_rng(CFG["bootstrap_seed"]).integers(n, size=(NBOOT, n))
    panels, lengths, suffix_rows = suffix_metrics(samples, n)
    summary = []
    for (p, threshold, k), v in sorted(panels.items()):
        keys = dict(protocol=p, min_probability_strict_gt=threshold, k=k)
        if (p,k) in lengths:
            length = lengths[p,k]
            keys["ntp_mean_suffix_length"] = safe_mean(length[:,0]).item()
            keys["nextlat_mean_suffix_length"] = safe_mean(length[:,1]).item()
        # Give only common-pair comparisons for standardized cohorts.
        assert np.array_equal(np.isfinite(v[:,0]),np.isfinite(v[:,1]))
        summary.extend(contrast_rows(v, draws, keys))
    changes = []
    for j, metric in enumerate(("cosine", "js_nats")):
        changes.extend(contrast_rows(geom[:,:,:,j], draws, {"metric": metric}))
    stats = geometry_metrics(meta, geom, draws)
    out.mkdir(parents=True, exist_ok=True)
    csv_out(out / "suffix_records.csv", suffix_rows)
    csv_out(out / "suffix_acceptance.csv", summary)
    csv_out(out / "equivalent_pairs.csv", geometry_rows)
    csv_out(out / "geometry_changes.csv", changes)
    csv_out(out / "geometry_correlations.csv", stats)
    (out / "behavioral_provenance.json").write_text(json.dumps({
        "evaluation_sha256": digest, "seeds": SEEDS, "conditions": ARMS,
        "pair_count": n, "suffix_count": len(suffix_rows),
        "sampling": {"directions": "left-to-right", "suffixes_per_pair": 30, "sampling_seed": 9182,
                     "temperature": 1, "top_k": None, "top_p": None, "total_token_cap": 100},
        "bootstrap": {"unit": "equivalent-state route pair", "repetitions": NBOOT,
                      "seed": CFG["bootstrap_seed"], "conditioning": "fixed training seeds",
                      "balance_seed": CFG["balancing_seed"]}}, indent=2)+"\n")
    print("BEHAVIORAL_DIAGNOSTICS_COMPLETE", out)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    main(a.raw, a.graph, a.out)
