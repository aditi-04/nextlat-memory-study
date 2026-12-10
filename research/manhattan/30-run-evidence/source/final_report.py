"""Build report-ready tables and vector figures from archived Manhattan case records."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CONFIG = json.loads(Path(__file__).with_name("final_evaluation.json").read_text())
ARMS = ["gpt", "weight-005", "weight-010", "weight-025", "half-weight",
        "full", "double-weight", "smooth-l1", "kl", "mtp"]
LABEL = dict(zip(ARMS, ["NTP", "0.05×", "0.10×", "0.25×", "0.50×", "1.00×",
                        "2.00×", "Smooth L1 only", "KL only", "MTP"]))
ROUTES = {"random_walk": "Random walk", "shortest_hops": "Shortest hops",
          "perturbed_hops": "Perturbed hops", "published_shortest": "Published shortest",
          "published_noisy": "Published noisy"}
METRICS = {
    "illegal_mass_given_turn_pct": lambda r: r["illegal_mass_given_turn"],
    "top1_legal_pct": lambda r: 100 * r["top1_legal"],
    "strict_success_pct": lambda r: 100 * (r["status"] == "success"),
    "ever_reached_pct": lambda r: 100 * r["reached"],
}


def read(path):
    return json.loads(path.read_text())


def save_csv(path, records):
    records = list(records)
    if not records:
        return
    fields = list(dict.fromkeys(k for row in records for k in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(records)


def wide_seed_rows(records, families):
    grouped = {}
    for record in records:
        family = record["family"]
        if family not in families:
            continue
        ident = family, record["cohort"], record["condition"], record["seed"]
        row = grouped.setdefault(ident, dict(zip(("family", "cohort", "condition", "seed"), ident)))
        name = record["metric"]
        row[name] = record["value"]
        if "delta_vs_ntp" in record:
            row[name + "_delta_vs_ntp"] = record["delta_vs_ntp"]
    return grouped.values()


class Metrics:
    def __init__(self):
        self.values = defaultdict(dict)
        self.cases = defaultdict(dict)
        self.source = {}
        self.draws = {}

    def add(self, family, cohort, metric, arm, seed, *, value=None, cases=None, source=None):
        key = family, cohort, metric, arm
        if cases is not None:
            vector = np.asarray(cases, dtype=float)
            self.cases[key][seed] = vector
            value = np.mean(vector)
        self.values[key][seed] = float(value)
        self.source[(*key, seed)] = source

    def fill_bootstrap_intervals(self, requests):
        for n, rows in requests.items():
            if n not in self.draws:
                draws = np.random.default_rng(CONFIG["bootstrap_seed"]).integers(
                    n, size=(CONFIG["bootstrap_draws"], n), dtype=np.int32)
                counts = np.zeros(draws.shape, dtype=np.float64)
                np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1 / n)
                self.draws[n] = counts
            for begin in range(0, len(rows), 64):
                chunk = rows[begin:begin + 64]
                statistics = self.draws[n] @ np.column_stack([vector for vector, *_ in chunk])
                bounds = np.quantile(statistics, [0.025, 0.975], axis=0).T
                for (_, record, lo, hi), interval in zip(chunk, bounds):
                    record[lo], record[hi] = interval.tolist()

    def summarize(self):
        per_seed, summaries = [], []
        intervals = defaultdict(list)
        for key, values in self.values.items():
            family, cohort, metric, arm = key
            common = dict(family=family, cohort=cohort, metric=metric, condition=arm)
            baseline = self.values.get((*key[:3], "gpt"), {})
            baseline_cases = self.cases.get((*key[:3], "gpt"), {})
            observed_cases = self.cases.get(key, {})
            differences = {}
            paired_vectors = []
            for seed, value in sorted(values.items()):
                row = dict(common, seed=seed, value=value, source=self.source[(*key, seed)])
                if seed in baseline:
                    differences[seed] = value - baseline[seed]
                    row.update(ntp=baseline[seed], delta_vs_ntp=differences[seed])
                if seed in observed_cases:
                    row["n_cases"] = len(observed_cases[seed])
                if seed in observed_cases and seed in baseline_cases and arm != "gpt":
                    paired = observed_cases[seed] - baseline_cases[seed]
                    paired_vectors.append(paired)
                    intervals[len(paired)].append((
                        paired, row, "case_bootstrap_ci95_lo", "case_bootstrap_ci95_hi"))
                per_seed.append(row)
            points = list(values.values())
            summary = dict(common, mean=float(np.mean(points)), n_seeds=len(points),
                           seeds=" ".join(map(str, sorted(values))),
                           seed_sd=float(np.std(points, ddof=1)) if len(points) > 1 else None)
            if differences:
                deltas = list(differences.values())
                summary.update(paired_seed_mean=float(np.mean(deltas)),
                               paired_seed_sd=float(np.std(deltas, ddof=1)) if len(deltas) > 1 else None)
            if paired_vectors:
                vector = np.mean(paired_vectors, axis=0)
                summary.update(bootstrap_seeds=len(paired_vectors), bootstrap_n_cases=len(vector))
                intervals[len(vector)].append((
                    vector, summary, "fixed_seed_paired_ci95_lo", "fixed_seed_paired_ci95_hi"))
            summaries.append(summary)
        self.fill_bootstrap_intervals(intervals)
        return per_seed, summaries


def win_rate(row):
    margins = np.asarray(row["final_turn_margins"])
    return 100 * np.mean((margins > 0) + 0.5 * (margins == 0))


def expected_calibration_error(raw):
    bins = np.asarray(raw["ece_bin"])
    errors = np.asarray(raw["correct"], dtype=float) - raw["confidence"]
    return 100 * sum(abs(np.sum(errors[bins == i])) for i in range(CONFIG["ece_bins"])) / len(bins)


def raw_inputs(root):
    metrics = Metrics()
    objective_rows, curve_rows = [], []
    seen_objective = {}
    route_records = {}
    cpu_navigation = {}
    hard_ids, ordinary_hashes = set(), set()
    route_hash = CONFIG["route_inputs_sha256"]
    for path in sorted((root / "objective-study").glob("seed-*/*.json")):
        row = read(path)
        seed, arm = row["seed"], row["condition"]
        if path.name != f"{arm}.json" or path.parent.name != f"seed-{seed}":
            raise ValueError(f"Objective path does not match record identity: {path}")
        objective_rows.append(row)
        seen_objective[seed, arm] = row
        three = sorted(row["pair_scores"]["3"], key=lambda r: r["pair_id"])
        hard_ids.add((row["matched_inputs_sha256"], tuple(case["pair_id"] for case in three)))
        ordinary_hashes.add(row["ordinary_inputs_sha256"])
        for metric, value in {
            "effective_rank": row["effective_rank"],
            "ordinary_illegal_pct": row["ordinary_illegal_mass_given_turn_pct"],
            "ordinary_top1_legal_pct": 100 * row["ordinary_top1_legal"],
            "legality_probe_pct": 100 * row["hardest_turn_legality_probe"],
            "same_cosine": row["same_state_cosine_distance"],
            "different_cosine": row["different_state_cosine_distance"],
        }.items():
            metrics.add("objective", "held_out", metric, arm, seed, value=value, source="objective")
        values = [win_rate(case) for case in three]
        if abs(np.mean(values) - 100 * row["matched_scores"]["3"]["final_turn_accuracy"]) > 1e-10:
            raise ValueError("Compared three-turn scores do not reproduce the saved summary.")
        metrics.add("objective", "held_out", "three_turn_accuracy_pct", arm, seed,
                    cases=values, source="objective")
        if "route_generalization" in row:
            r = row["route_generalization"]
            if r["inputs_sha256"] != route_hash:
                raise ValueError("Unexpected frozen route hash in the objective archive.")
            route_records[seed, arm] = ("archived_summary", r["metrics"], {})
    if len(hard_ids) > 1 or len(ordinary_hashes) > 1:
        raise ValueError("The objective rows used different held-out inputs.")

    for path in sorted((root / "route-generalization").glob("seed-*.json")):
        r = read(path)
        if r["inputs_sha256"] != route_hash:
            raise ValueError("Unexpected frozen route hash in the route archive.")
        arm = "full" if r["arm"] == "nextlat" else r["arm"]
        route_records[r["seed"], arm] = ("archived_cases", r["metrics"], r["cases"])
    for path in sorted(root.glob("seed-*/*/diagnostics.json")):
        r = read(path)
        arm = "full" if r["algorithm"] == "nextlat" else r["algorithm"]
        for cohort in ("same", "different"):
            for metric, field in (("cosine", "cosine_distance"), ("js_nats", "next_token_js")):
                metrics.add("geometry", cohort, metric, arm, r["seed"],
                            cases=[x[field] for x in r[cohort]], source="archived_cases")
        metrics.add("geometry", "same", "strict_sequence_compression", arm, r["seed"],
                    value=r["metrics"]["sequence_compression_precision"], source="archived_cases")

    cal_hashes = set()
    files = sorted((root / "final-manhattan").glob("seed-*/*.json"))
    for path in files:
        r = read(path)
        seed, arm = r["seed"], r["condition"]
        if r["settings"]["steps"] != CONFIG["training_steps"] or r["settings"]["seed"] != seed:
            raise ValueError(f"Unexpected training checkpoint in {path}")
        if r["phase"] in ("curves", "curves-cpu"):
            environment = "cpu" if r["phase"] == "curves-cpu" else "cuda"
            for x in r["milestones"]:
                fields = {"effective_rank": x["effective_rank"], "illegal_pct": x["illegal_pct"],
                          "three_turn_accuracy_pct": x["three_turn_accuracy"] * 100,
                          **x["heldout_losses"]}
                curve_rows.append({"seed": seed, "condition": arm, "step": x["step"],
                                   "inference_device": environment, **fields})
                for key, value in fields.items():
                    metrics.add(f"milestone_{environment}", str(x["step"]), key, arm, seed,
                                value=value, source="saved_checkpoint")
            continue
        if r["route_inputs_sha256"] != route_hash:
            raise ValueError(f"The final evaluator used different route inputs in {path}")
        if r["phase"] == "navigation-cpu":
            cpu_navigation[seed, arm] = r
            continue
        if r["phase"] == "routes":
            route_records[seed, arm] = (r["route_source"], r["route_metrics"], r["route_cases"])
            continue
        environment = r.get("inference", {}).get("device", "cuda")
        for cohort, rows in r["geometry"].items():
            ids = [x["pair"] for x in rows]
            if ids != list(range(len(rows))):
                raise ValueError("Geometry pair order changed.")
            for metric in ("cosine", "js_nats"):
                family = "geometry_cpu" if r["phase"] == "screen" else "geometry"
                metrics.add(family, cohort, metric, arm, seed, cases=[x[metric] for x in rows],
                            source=f"reevaluated_{environment}")
        fit = r["calibration"]
        cal_hashes.add(fit["inputs_sha256"])
        family = "calibration_cpu" if r["phase"] == "screen" else "calibration"
        metrics.add(family, "fit", "temperature", arm, seed, value=fit["temperature"],
                    source="held_out_fit")
        for cohort, panels in r["calibrated_test"].items():
            if r["phase"] == "screen":
                for k, field in (("illegal_mass_given_turn_pct", "illegal_mass_given_turn"),
                                 ("top1_legal_pct", "top1_legal_pct")):
                    if field in panels["raw"]:
                        # All CPU replay comparisons are kept in their own family.
                        metrics.add("teacher_forced_cpu", cohort, k, arm, seed,
                                    cases=panels["raw"][field], source="cpu_fp32")
            if panels["raw"]["correct"] != panels["calibrated"]["correct"]:
                raise ValueError("Temperature scaling changed the observed-token top-1 decision.")
            for variant, raw in panels.items():
                for metric in ("illegal_mass_given_turn", "illegal_mass_full_vocab", "entropy_full_nats",
                               "entropy_turn_nats", "nll", "brier", "confidence", "correct", "top1_legal_pct"):
                    if metric in raw:
                        family = "calibration_cpu" if r["phase"] == "screen" else "calibration"
                        metrics.add(family, f"{cohort}/{variant}", metric, arm, seed,
                                    cases=raw[metric], source=f"untouched_test_{environment}")
                metrics.add(family, f"{cohort}/{variant}", "ece_pct", arm, seed,
                            value=expected_calibration_error(raw), source=f"untouched_test_{environment}")
            for metric in ("illegal_mass_given_turn", "illegal_mass_full_vocab", "entropy_turn_nats",
                           "entropy_full_nats", "nll", "brier"):
                change = np.array(panels["calibrated"][metric]) - panels["raw"][metric]
                response = "calibration_cpu_response" if r["phase"] == "screen" else "calibration_response"
                metrics.add(response, cohort, metric, arm, seed, cases=change,
                            source=f"untouched_test_{environment}")
        for cohort, rows in r.get("oracle_cases", {}).items():
            for name in ("strict_success_pct", "ever_reached_pct"):
                oracle = np.asarray([METRICS[name](case) for case in rows])
                metrics.add("oracle", cohort, name, arm, seed, cases=oracle, source="oracle_mask")
                native = route_records.get((seed, arm), (None, {}, {}))[2].get(cohort)
                if native:
                    effect = oracle - [METRICS[name](case) for case in native]
                    metrics.add("oracle_response", cohort, name, arm, seed, cases=effect,
                                source="oracle_minus_native")
    if len(cal_hashes) > 1:
        raise ValueError("Calibration examples were changed across checkpoints.")
    for (seed, arm), (source, summary, cases) in route_records.items():
        for cohort, row in summary.items():
            for name, fn in METRICS.items():
                vector = [fn(case) for case in cases[cohort]] if cohort in cases else None
                metrics.add("route", cohort, name, arm, seed, cases=vector, value=row[name], source=source)
                if cohort in ("shortest_hops", "perturbed_hops"):
                    random = summary["random_walk"][name]
                    diff = np.asarray(vector) - [fn(c) for c in cases["random_walk"]] if vector is not None else None
                    metrics.add("matched_policy_shift", cohort, name, arm, seed, cases=diff,
                                value=row[name] - random, source=source)
    for (seed, arm), r in cpu_navigation.items():
        for cohort, cases in r["route_cases"].items():
            for name, fn in METRICS.items():
                native = np.asarray([fn(case) for case in cases])
                metrics.add("route_cpu", cohort, name, arm, seed, cases=native, source="cpu_fp32_cached")
                if cohort in ("shortest_hops", "perturbed_hops"):
                    rw = [fn(case) for case in r["route_cases"]["random_walk"]]
                    metrics.add("matched_policy_shift_cpu", cohort, name, arm, seed, cases=native - rw,
                                source="cpu_fp32_cached")
                if cohort in r.get("oracle_cases", {}) and name in ("strict_success_pct", "ever_reached_pct"):
                    masked = np.asarray([fn(case) for case in r["oracle_cases"][cohort]])
                    metrics.add("oracle_cpu", cohort, name, arm, seed, cases=masked, source="cpu_fp32_cached")
                    metrics.add("oracle_response_cpu", cohort, name, arm, seed, cases=masked - native,
                                source="cpu_fp32_cached")
    return metrics, objective_rows, curve_rows, route_records, cpu_navigation


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": .6, "xtick.major.width": .6,
                         "ytick.major.width": .6, "grid.linewidth": .55, "grid.alpha": .25,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})


def figure_out(fig, out, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def objective_figure(out, data):
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 4.0), layout="constrained", sharey=True)
    fields = [("effective_rank", "Effective rank"),
              ("ordinary_illegal_pct", "Illegal-turn probability (%)"),
              ("three_turn_accuracy_pct", "Three-turn accuracy (%)")]
    colors = ("#1c6d86", "#c66a32", "#624877")
    for axis, (metric, label) in zip(axes, fields):
        for y, arm in enumerate(ARMS):
            values = data.values.get(("objective", "held_out", metric, arm), {})
            for seed, value in values.items():
                j = CONFIG["seeds"].index(seed)
                axis.scatter(value, y + (j - 1) * .14, s=18, color=colors[j], alpha=.86, zorder=2,
                             label=str(seed) if y == 0 else None)
            if values:
                axis.scatter(np.mean(list(values.values())), y, s=25, c="black", marker="|", zorder=3)
        axis.set_xlabel(label)
        axis.grid(axis="x")
    counts = [len(data.values.get(("objective", "held_out", "effective_rank", a), {})) for a in ARMS]
    axes[0].set_yticks(range(len(ARMS)), [
        LABEL[a] if n == 3 else f"{LABEL[a]}  ({n}/3)" for a, n in zip(ARMS, counts)])
    axes[0].set_ylim(len(ARMS) - .55, -.55)
    handles, labels = axes[-1].get_legend_handles_labels()
    if handles:
        from matplotlib.lines import Line2D
        handles.append(Line2D([], [], c="black", linestyle="none", marker="|"))
        fig.legend(handles, [*labels, "Mean"], loc="outside upper center", ncols=4,
                   frameon=False, fontsize=8)
    figure_out(fig, out, "objective-compression-and-legality")


def route_figure(out, summaries, family):
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 4.8), layout="constrained", sharey=True)
    fields = [("illegal_mass_given_turn_pct", "Illegal-turn probability"),
              ("top1_legal_pct", "Top-1 legality"),
              ("ever_reached_pct", "Destination reached"),
              ("strict_success_pct", "Destination + EOS")]
    colors = plt.get_cmap("tab10").colors
    lookup = {(r["condition"], r["cohort"], r["metric"]): r
              for r in summaries if r["family"] == family}
    plot_arms = [arm for arm in ARMS if arm != "gpt"
                 and any((arm, k, fields[0][0]) in lookup for k in ROUTES)]
    for ax, (metric, title) in zip(axes, fields):
        ax.axvline(0, color=".35", lw=.7, ls="--")
        for y, arm in enumerate(plot_arms):
            for i, (cohort, label) in enumerate(ROUTES.items()):
                row = lookup.get((arm, cohort, metric))
                if row:
                    center = row["paired_seed_mean"]
                    pos = y + (i - 2) * .13
                    if row.get("bootstrap_seeds") == row["n_seeds"] and "fixed_seed_paired_ci95_lo" in row:
                        ax.hlines(pos, row["fixed_seed_paired_ci95_lo"], row["fixed_seed_paired_ci95_hi"],
                                  color=colors[i], lw=.7)
                    ax.scatter(center, pos, s=15, c=[colors[i]], label=label if y == 0 else None)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("Difference from matched NTP (pp)")
        ax.grid(axis="x")
    counts = [lookup[arm, "random_walk", fields[0][0]]["n_seeds"] for arm in plot_arms]
    axes[0].set_yticks(range(len(plot_arms)), [
        LABEL[a] if n == 3 else f"{LABEL[a]}  ({n}/3)" for a, n in zip(plot_arms, counts)])
    axes[0].set_ylim(max(.55, len(plot_arms) - .55), -.55)
    handles, labels = axes[-1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside upper center", ncols=5, fontsize=8, frameon=False)
    if family == "route_cpu":
        fig.suptitle("CPU FP32 replay", fontsize=9)
    figure_out(fig, out, "route-transfer-paired" if family == "route" else "route-transfer-cpu-paired")


def diagnostics_figures(out, summaries, curves):
    cal = {(r["condition"], r["cohort"], r["metric"]): r for r in summaries if r["family"] == "calibration"}
    if not any(("full", f"{c}/calibrated", "illegal_mass_given_turn") in cal for c in ROUTES):
        cal = {(r["condition"], r["cohort"], r["metric"]): r for r in summaries if r["family"] == "calibration_cpu"}
    if any(("full", f"{c}/calibrated", "illegal_mass_given_turn") in cal for c in ROUTES):
        fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharey=True, layout="constrained")
        for ax, field, label in zip(axes, ("illegal_mass_given_turn", "entropy_turn_nats"),
                                   ("Illegal-turn mass (pp)", "Turn entropy (nats)")):
            ax.axvline(0, ls="--", color=".4", lw=.65)
            for y, cohort in enumerate(ROUTES):
                for i, variant in enumerate(("raw", "calibrated")):
                    row = cal.get(("full", f"{cohort}/{variant}", field))
                    if row and "paired_seed_mean" in row:
                        pos = y + .10 * (2 * i - 1)
                        ax.scatter(row["paired_seed_mean"], pos, c=("#326980" if i == 0 else "#be6c37"),
                                   label=variant.title() if y == 0 else None, s=22)
                        if "fixed_seed_paired_ci95_lo" in row:
                            ax.hlines(pos, row["fixed_seed_paired_ci95_lo"], row["fixed_seed_paired_ci95_hi"],
                                      color=("#326980" if i == 0 else "#be6c37"), lw=1)
            ax.set_xlabel("Full NextLat − NTP\n" + label)
            ax.grid(axis="x")
        axes[0].set_yticks(range(len(ROUTES)), list(ROUTES.values()))
        axes[0].invert_yaxis()
        handles, labels = axes[1].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
        figure_out(fig, out, "calibration-and-entropy")
    complete = {(r["condition"], r["seed"]) for r in curves if r["inference_device"] == "cuda"}
    curve_device = "cuda" if all((a, seed) in complete for a in ("gpt", "full")
                                  for seed in CONFIG["seeds"]) else "cpu"
    if not any(r["inference_device"] == curve_device for r in curves):
        curve_device = "cuda"
    curves = [r for r in curves if r["inference_device"] == curve_device]
    if any(row["condition"] in ("gpt", "full") for row in curves):
        fig, axes = plt.subplots(2, 3, figsize=(8, 4.5), layout="constrained")
        fig.suptitle(f"Saved checkpoints · {curve_device.upper()} inference", fontsize=9)
        for ax, (key, label) in zip(axes.flat, [
            ("effective_rank", "Effective rank"), ("illegal_pct", "Illegal-turn probability (%)"),
            ("three_turn_accuracy_pct", "Three-turn accuracy (%)"), ("next_token_loss", "NTP loss"),
            ("mse_loss", "Smooth L1 loss"), ("kl_loss", "KL loss")]):
            for arm, c in (("gpt", "#326980"), ("full", "#be6c37")):
                for seed in CONFIG["seeds"]:
                    rows = sorted((r for r in curves if r["seed"] == seed and r["condition"] == arm
                                   and key in r), key=lambda r: r["step"])
                    if rows:
                        ax.plot([r["step"] for r in rows], [r[key] for r in rows],
                                color=c, marker="o", ms=3, alpha=.7,
                                label=LABEL[arm] if seed == CONFIG["seeds"][0] else None)
            ax.set_ylabel(label)
            ax.set_xlabel("Training step")
            ax.grid(axis="y")
        if axes[0, 0].get_legend_handles_labels()[0]:
            axes[0, 0].legend(frameon=False)
        figure_out(fig, out, "checkpoint-trajectories")
    for family in ("geometry", "geometry_cpu"):
        geom = {(r["condition"], r["cohort"], r["metric"]): r for r in summaries if r["family"] == family}
        if not geom:
            continue
        arms = [arm for arm in ARMS if (arm, "same", "cosine") in geom]
        fig, axes = plt.subplots(1, 2, figsize=(7, max(2.8, .42 * len(arms) + .8)), sharey=True,
                                 layout="constrained")
        labels = ("Cosine distance", "Jensen–Shannon divergence (nats)")
        for ax, metric, label in zip(axes, ("cosine", "js_nats"), labels):
            for y, arm in enumerate(arms):
                for i, cohort in enumerate(("same", "different")):
                    r = geom[(arm, cohort, metric)]
                    position = y + .12 * (2 * i - 1)
                    color = "#326980" if i == 0 else "#be6c37"
                    ax.scatter(r["mean"], position,
                               label=f"{cohort.capitalize()} intersection" if y == 0 else None,
                               color=color, s=21)
                    if r["seed_sd"] is not None:
                        ax.hlines(position, r["mean"] - r["seed_sd"], r["mean"] + r["seed_sd"],
                                  color=color, linewidth=.7)
            ax.set_xlabel(label)
            ax.grid(axis="x")
        counts = [geom[a, "same", "cosine"]["n_seeds"] for a in arms]
        axes[0].set_yticks(range(len(arms)), [
            LABEL[a] if n == 3 else f"{LABEL[a]}  ({n}/3)" for a, n in zip(arms, counts)])
        axes[0].set_ylim(len(arms) - .5, -.5)
        handles, labels = axes[1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False, fontsize=8)
        figure_out(fig, out, "matched-state-geometry" + ("-cpu" if family == "geometry_cpu" else ""))
    oracle_family = "oracle" if any(r["family"] == "oracle" and r["condition"] == "full"
                                   and r.get("paired_seed_mean") is not None for r in summaries) else "oracle_cpu"
    native_family = "route" if oracle_family == "oracle" else "route_cpu"
    if any(r["family"] == oracle_family for r in summaries):
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), sharey=True, layout="constrained")
        for ax, metric, title in zip(axes, ("ever_reached_pct", "strict_success_pct"),
                                     ("Destination reached", "Destination + EOS")):
            ax.axvline(0, lw=.7, color=".4", ls="--")
            for y, key in enumerate(ROUTES):
                for panel, family in enumerate((native_family, oracle_family)):
                    rows = [r for r in summaries if (r["family"], r["condition"], r["cohort"], r["metric"])
                            == (family, "full", key, metric) and "paired_seed_mean" in r]
                    if rows:
                        row = rows[0]
                        color = "#326980" if panel == 0 else "#be6c37"
                        yy = y + .12 * (2 * panel - 1)
                        ax.scatter(row["paired_seed_mean"], yy, s=21, color=color,
                                   label=("Native", "Oracle mask")[panel] if y == 0 else None)
                        if "fixed_seed_paired_ci95_lo" in row:
                            ax.hlines(yy, row["fixed_seed_paired_ci95_lo"],
                                      row["fixed_seed_paired_ci95_hi"], color=color, lw=.7)
            ax.set_title(title, loc="left", fontsize=9)
            ax.set_xlabel("Full NextLat − NTP (pp)")
            ax.grid(axis="x")
        axes[0].set_yticks(range(len(ROUTES)), list(ROUTES.values()))
        axes[0].invert_yaxis()
        handles, labels = axes[1].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
        if oracle_family == "oracle_cpu":
            fig.suptitle("CPU FP32 replay", fontsize=9)
        figure_out(fig, out, "native-and-oracle-navigation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tables, figures = args.out / "tables", args.out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    data, objective, curves, routes, cpu_navigation = raw_inputs(args.raw)
    seeds, summary = data.summarize()
    save_csv(tables / "individual-seeds.csv", seeds)
    save_csv(tables / "matched-comparisons.csv", summary)
    save_csv(tables / "objectives-by-seed.csv", wide_seed_rows(seeds, {"objective"}))
    save_csv(tables / "routes-by-seed.csv", wide_seed_rows(seeds, {
        "route", "route_cpu", "teacher_forced_cpu", "oracle", "oracle_cpu"}))
    save_csv(tables / "training-milestones.csv", curves)
    ids = {(r["seed"], r["condition"]) for r in objective}
    coverage = [{"seed": s, "condition": a, "objective": (s, a) in ids,
                 "route_summary": (s, a) in routes,
                 "route_case_records": bool(routes.get((s, a), (None, None, {}))[2]),
                 "cpu_native_rollout": (s, a) in cpu_navigation,
                 "cpu_oracle_rollout": bool(cpu_navigation.get((s, a), {}).get("oracle_cases")),
                 "cpu_screen": (args.raw / "final-manhattan" / f"seed-{s}" / f"{a}-screen.json").is_file(),
                 "calibration_oracle_geometry": (args.raw / "final-manhattan" / f"seed-{s}" / f"{a}-diagnostics.json").is_file(),
                 "checkpoint_stages_cuda": " ".join(str(r["step"]) for r in curves
                            if (r["seed"], r["condition"], r["inference_device"]) == (s, a, "cuda")),
                 "checkpoint_stages_cpu": " ".join(str(r["step"]) for r in curves
                            if (r["seed"], r["condition"], r["inference_device"]) == (s, a, "cpu"))}
                for a in ARMS for s in CONFIG["seeds"]]
    save_csv(tables / "coverage.csv", coverage)
    style()
    objective_figure(figures, data)
    route_figure(figures, summary, "route")
    if cpu_navigation:
        route_figure(figures, summary, "route_cpu")
    diagnostics_figures(figures, summary, curves)
    print(json.dumps({"objective": len(ids), "route_summary": len(routes),
                      "route_raw": sum(bool(r[2]) for r in routes.values()),
                      "diagnostics": sum(r["calibration_oracle_geometry"] for r in coverage),
                      "cpu_screen": sum(r["cpu_screen"] for r in coverage),
                      "cpu_native_rollout": len(cpu_navigation),
                      "cpu_oracle_rollout": sum(r["cpu_oracle_rollout"] for r in coverage),
                      "curves": sum(bool(r["checkpoint_stages_cuda"]) for r in coverage),
                      "curves_cpu": sum(bool(r["checkpoint_stages_cpu"]) for r in coverage)}))


if __name__ == "__main__":
    main()
