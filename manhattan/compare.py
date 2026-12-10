"""Aggregate matched Manhattan checkpoint diagnostics across training seeds."""
import argparse
import json
from pathlib import Path

import numpy as np


def sample_summary(pairs):
    if any("samples" not in pair for pair in pairs):
        return None
    samples = [sample for pair in pairs for sample in pair["samples"]]
    failures = [sample for sample in samples if sample["first_below_threshold"] is not None]
    legal_completions = [sample for sample in samples
                         if sample["first_illegal_token"] is None and sample["ended"]]
    counts = [sum(sample["first_below_threshold"] is None for sample in pair["samples"])
              for pair in pairs]
    return {
        "samples": len(samples),
        "acceptance_rate": 1 - len(failures) / len(samples),
        "pairs_with_zero_accepted": counts.count(0),
        "accepted_per_pair": counts,
        "first_failure_median_token": (
            float(np.median([sample["first_below_threshold"] + 1 for sample in failures]))
            if failures else None
        ),
        "failed_with_illegal_token_at_or_before_threshold_crossing": sum(
            sample["first_illegal_token"] is not None
            and sample["first_illegal_token"] <= sample["first_below_threshold"]
            for sample in failures
        ),
        "samples_with_illegal_token": sum(sample["first_illegal_token"] is not None for sample in samples),
        "samples_with_legal_completion": len(legal_completions),
        "legal_completions_accepted": sum(
            sample["first_below_threshold"] is None for sample in legal_completions
        ),
        "samples_truncated_at_cap": sum(not sample["ended"] for sample in samples),
    }


def read_pair(root, seed):
    gpt, nextlat = (
        json.loads((root / f"seed-{seed}" / arm / "diagnostics.json").read_text())
        for arm in ("gpt", "nextlat")
    )
    for record, arm in ((gpt, "gpt"), (nextlat, "nextlat")):
        if record["seed"] != seed or record["algorithm"] != arm:
            raise ValueError(f"Unexpected diagnostic identity for seed {seed} and {arm}.")
    for key in ("evaluation_sha256", "step"):
        if gpt[key] != nextlat[key]:
            raise ValueError(f"Different {key} for seed {seed}.")
    for kind in ("same", "different"):
        ids = [pair["pair"] for pair in gpt[kind]]
        if ids != list(range(len(ids))) or ids != [pair["pair"] for pair in nextlat[kind]]:
            raise ValueError(f"Misaligned {kind} pairs for seed {seed}.")
    return gpt, nextlat


def compare(root, seeds):
    rows = []
    pair_deltas = []
    identity = None
    for seed in seeds:
        gpt, nextlat = read_pair(root, seed)
        signature = (gpt["evaluation_sha256"], gpt["step"])
        if identity is not None and identity != signature:
            raise ValueError("Seeds used different evaluation data or training budgets.")
        identity = signature
        shrink = np.array([a["cosine_distance"] - b["cosine_distance"]
                           for a, b in zip(gpt["different"], nextlat["different"])])
        margins = [np.array([pair["suffix_log_probability_margins"]
                             for pair in record["different"]]) for record in (gpt, nextlat)]
        scores = [np.select([arm > 0, arm == 0], [1.0, 0.5], default=0.0) for arm in margins]
        margin_loss = (margins[0] - margins[1]).mean(axis=1)
        accuracy_delta = (scores[1] - scores[0]).mean(axis=1)
        pair_deltas.append(accuracy_delta)
        large_shrink = np.argsort(shrink, kind="stable")[-max(1, len(shrink) // 4):]
        rest = np.setdiff1d(np.arange(len(shrink)), large_shrink)
        rows.append({
            "seed": seed,
            "gpt": {**gpt["metrics"], "sampled_suffix_diagnostics": sample_summary(gpt["same"])},
            "nextlat": {**nextlat["metrics"], "sampled_suffix_diagnostics": sample_summary(nextlat["same"])},
            "different_pair_shrink_vs_margin_loss_pearson": (
                float(np.corrcoef(shrink, margin_loss)[0, 1])
                if np.std(shrink) > 0 and np.std(margin_loss) > 0 else None
            ),
            "continuation_accuracy_delta_in_most_shrunk_quarter": float(accuracy_delta[large_shrink].mean()),
            "continuation_accuracy_delta_in_other_pairs": (
                float(accuracy_delta[rest].mean()) if len(rest) else None
            ),
        })
    mean_pair_delta = np.mean(pair_deltas, axis=0)
    # Resample pairs jointly across seeds, retaining both directions and both arms.
    draws = np.random.default_rng(1234).integers(
        len(mean_pair_delta), size=(10_000, len(mean_pair_delta))
    )
    bootstrap = mean_pair_delta[draws].mean(axis=1)
    return {
        "evaluation_sha256": identity[0], "step": identity[1], "seeds": rows,
        "mean_continuation_accuracy_delta_nextlat_minus_gpt": float(mean_pair_delta.mean()),
        "paired_evaluation_bootstrap_95_percent_ci_fixed_training_seeds": (
            np.quantile(bootstrap, [0.025, 0.975]).tolist()
        ),
    }


def plot_comparison(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = summary["seeds"]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.65), layout="constrained")
    panels = (
        ("same_cosine_distance", "Same-intersection cosine distance", 1),
        ("distinguishing_suffix_accuracy", "Distinguishing-continuation accuracy (%)", 100),
    )
    for ax, (key, label, scale) in zip(axes, panels):
        gpt = [row["gpt"][key] * scale for row in rows]
        nextlat = [row["nextlat"][key] * scale for row in rows]
        ax.plot(x, gpt, "o-", color="#2868a3", linewidth=1.2, label="NTP")
        ax.plot(x, nextlat, "s-", color="#a85125", linewidth=1.2, label="NextLat")
        ax.set_xlabel("Training seed")
        ax.set_ylabel(label)
        ax.set_xticks(x, [row["seed"] for row in rows])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.90", linewidth=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(top=100)
    axes[0].legend(frameon=False, loc="best", fontsize=9)
    fig.savefig(path, dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Training seeds must be unique.")
    summary = compare(args.root, args.seeds)
    if args.figure:
        plot_comparison(summary, args.figure)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
