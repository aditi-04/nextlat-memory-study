"""Aggregate the matched Manhattan retraining results after all six evaluations."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, stdev

SEEDS = (1234, 1235, 1236)
ARMS = ("gpt", "nextlat")
METRICS = ("destination_reached", "destination_plus_eos", "valid_route")


def compare(root):
    pair_bytes = (root / "heldout-pairs.json").read_bytes()
    pair_hash = hashlib.sha256(pair_bytes).hexdigest()
    pairs = json.loads(pair_bytes)["pairs"]
    reports = {}
    for seed in SEEDS:
        for arm in ARMS:
            path = root / f"seed-{seed}" / arm / "endpoint-generalization.json"
            if not path.is_file():
                print(f"WAITING {seed} {arm}")
                continue
            report = json.loads(path.read_text())
            if (report["seed"], report["arm"], report["step"]) != (seed, arm, 5645):
                raise ValueError(f"Unexpected checkpoint identity in {path}")
            if (report["pairs_sha256"] != pair_hash
                    or [row["pair"] for row in report["cases"]] != pairs):
                raise ValueError(f"Evaluation pairs differ in {path}")
            reports[(seed, arm)] = report

    if len(reports) != len(SEEDS) * len(ARMS):
        return False

    rows = []
    for metric in METRICS:
        gpt = [100 * reports[seed, "gpt"]["rates"][metric] for seed in SEEDS]
        nextlat = [100 * reports[seed, "nextlat"]["rates"][metric] for seed in SEEDS]
        differences = [n - g for g, n in zip(gpt, nextlat)]
        rows.append({
            "metric": metric,
            "gpt_mean_pct": mean(gpt),
            "gpt_seed_sd_pp": stdev(gpt),
            "nextlat_mean_pct": mean(nextlat),
            "nextlat_seed_sd_pp": stdev(nextlat),
            "nextlat_minus_gpt_pp": mean(differences),
            "paired_difference_seed_sd_pp": stdev(differences),
        })
    temporary = root / f"comparison.csv.{os.getpid()}.tmp"
    with temporary.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(root / "comparison.csv")
    print(json.dumps({"seeds": SEEDS, "pairs_per_seed": len(pairs), "results": rows}, indent=2))
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if compare(args.root) else 3)
