"""Write a results snapshot from the current, possibly incomplete, evaluation tables."""
import csv
from pathlib import Path
import sys

out = Path(sys.argv[1])
with (out / "tables/matched-comparisons.csv").open() as f:
    rows = {(r["family"], r["cohort"], r["metric"], r["condition"]): r
            for r in csv.DictReader(f)}
with (out / "tables/coverage.csv").open() as f:
    coverage = list(csv.DictReader(f))
labels = {"gpt": "NTP", "full": "Full NextLat", "weight-005": "0.05×", "weight-010": "0.10×",
          "weight-025": "0.25×", "half-weight": "0.50×", "double-weight": "2.00×",
          "smooth-l1": "Smooth L1 only", "kl": "KL only", "mtp": "MTP"}
order = ["gpt", "weight-005", "weight-010", "weight-025", "half-weight", "full",
         "double-weight", "smooth-l1", "kl", "mtp"]
cohorts = {"random_walk": "Random walk", "shortest_hops": "Shortest hops",
           "perturbed_hops": "Perturbed hops", "published_shortest": "Published shortest",
           "published_noisy": "Published noisy"}
obj_count = sum(r["objective"] == "True" for r in coverage)
route_count = sum(r["route_summary"] == "True" for r in coverage)
raw_route_count = sum(r["route_case_records"] == "True" for r in coverage)
cpu_count = sum(r["cpu_screen"] == "True" for r in coverage)
cpu_navigation = sum(r["cpu_native_rollout"] == "True" for r in coverage)
cpu_oracle = sum(r["cpu_oracle_rollout"] == "True" for r in coverage)
diagnostic_count = sum(r["calibration_oracle_geometry"] == "True" for r in coverage)
curves_cuda = sum(bool(r["checkpoint_stages_cuda"]) for r in coverage)
curves_cpu = sum(bool(r["checkpoint_stages_cpu"]) for r in coverage)


def metric(family, cohort, key, arm):
    return rows.get((family, cohort, key, arm), {})


def val(row, col="mean", digits=2, sign=False):
    number = row.get(col)
    return f"{float(number):{'+' if sign else ''}.{digits}f}" if number else "—"


def ci(row, digits=2):
    lo = val(row, "fixed_seed_paired_ci95_lo", digits)
    hi = val(row, "fixed_seed_paired_ci95_hi", digits)
    return f"[{lo}, {hi}]" if lo != "—" else "—"


def count(flag):
    return sum(r[flag] == "True" for r in coverage)


notes = [
    "# Manhattan final-report evidence",
    "",
    "## Coverage",
    "",
    "| Experiment | Verified model–seed records |",
    "| --- | ---: |",
    f"| Objective results | {obj_count}/30 |",
    f"| Native route rollout summary | {route_count}/30 |",
    f"| Native route rollout case records | {raw_route_count}/30 |",
    f"| CPU teacher-forced calibration | {cpu_count}/30 |",
    f"| CPU native rollout replay | {cpu_navigation}/30 |",
    f"| CPU oracle rollout replay | {cpu_oracle}/6 reference |",
    f"| GPU calibration and geometry diagnostics | {diagnostic_count}/30 |",
    f"| Saved-checkpoint trajectories | {curves_cuda}/30 GPU, {curves_cpu}/30 CPU |",
    "",
    "See the [coverage table](tables/coverage.csv) for the exact missing cells.",
    "",
    "## P0 · Objective sweep",
    "",
    "| Condition | Seeds | Effective rank | Ordinary illegal-turn mass (%) | Three-turn accuracy (%) | Three-turn difference vs NTP (pp, 95% paired case interval) |",
    "| --- | ---: | ---: | ---: | ---: | --- |",
]
for arm in order:
    h = lambda key: metric("objective", "held_out", key, arm)
    rank, illegal, hard = h("effective_rank"), h("ordinary_illegal_pct"), h("three_turn_accuracy_pct")
    effect = "—" if arm == "gpt" else f"{val(hard, 'paired_seed_mean', sign=True)} {ci(hard)}"
    notes.append(f"| {labels[arm]} | {rank.get('n_seeds', '0')} | {val(rank)} | {val(illegal)} | {val(hard)} | {effect} |")

notes += [
    "",
    "Differences use the NTP run with the same seed. The ordinary test and the three-turn stress test use different inputs from the route-policy cohorts.",
    "",
    "### Route transfer · full NextLat minus matched NTP",
    "",
    "| Cohort | Seeds | Illegal-turn mass (pp) | Top-1 legality (pp) | Destination reached (pp) | Destination + EOS (pp) |",
    "| --- | ---: | --- | --- | --- | --- |",
]
for key, label in cohorts.items():
    match = [
        metric("route", key, m, "full") for m in (
            "illegal_mass_given_turn_pct", "top1_legal_pct", "ever_reached_pct", "strict_success_pct"
        )
    ]
    columns = " | ".join(f"{val(r, 'paired_seed_mean', sign=True)} {ci(r)}" for r in match)
    notes.append(f"| {label} | {match[0].get('n_seeds', '0')} | {columns} |")
if cpu_navigation:
    notes += ["", "### CPU native navigation · full NextLat minus matched NTP", "",
              "| Cohort | Matched seeds | Illegal-turn mass (pp) | Top-1 legality (pp) | Destination reached (pp) | Destination + EOS (pp) |",
              "| --- | ---: | --- | --- | --- | --- |"]
    for key, label in cohorts.items():
        d = [metric("route_cpu", key, m, "full") for m in (
            "illegal_mass_given_turn_pct", "top1_legal_pct", "ever_reached_pct", "strict_success_pct")]
        cols = " | ".join(f"{val(r, 'paired_seed_mean', sign=True)} {ci(r)}" for r in d)
        notes.append(f"| {label} | {d[0].get('bootstrap_seeds', '—')} | {cols} |")
notes += [
    "",
    "The additional conditions appear in the long-form [matched comparison table](tables/matched-comparisons.csv). The CPU teacher-forced replay contains legality and probability estimates for the identical input cases. Destination measures require a native rollout record.",
    "",
    "## P1 · Calibration and training progress",
    "",
]
families = [f for f in ("calibration", "calibration_cpu")
            if metric(f, "random_walk/calibrated", "illegal_mass_given_turn", "full").get("paired_seed_mean")]
if families:
    # Require matched data captured at a common numerical precision throughout a table.
    for f in families:
        title = "GPU BF16" if f == "calibration" else "CPU FP32"
        notes += [f"### {title} calibration replay · full NextLat minus matched NTP", "",
                  "| Cohort | Seeds | Raw illegal-turn gap (pp) | Calibrated gap (pp) | Raw turn entropy gap (nats) | Calibrated gap (nats) |",
                  "| --- | ---: | --- | --- | ---: | ---: |"]
        for key, label in cohorts.items():
            a, b = [metric(f, f"{key}/{v}", "illegal_mass_given_turn", "full") for v in ("raw", "calibrated")]
            c, d = [metric(f, f"{key}/{v}", "entropy_turn_nats", "full") for v in ("raw", "calibrated")]
            seeds = b.get("bootstrap_seeds", "—")
            notes.append(f"| {label} | {seeds} | {val(a, 'paired_seed_mean', sign=True)} {ci(a)} | "
                         f"{val(b, 'paired_seed_mean', sign=True)} {ci(b)} | "
                         f"{val(c, 'paired_seed_mean', 3, True)} | {val(d, 'paired_seed_mean', 3, True)} |")
        notes += [""]
    notes += ["Temperatures were fitted on the separate random-walk split. The gap after recalibration measures sensitivity to score sharpness. It does not identify the training-time mechanism. Argmax legality is unaffected by a positive scalar temperature.", ""]
else:
    notes += ["No matched calibration replay is present in this snapshot.", ""]
if curves_cpu or curves_cuda:
    notes += ["The [milestone table](tables/training-milestones.csv) contains the measured rank, held-out losses and legality at saved steps for each inference precision.", ""]
    environment = "cuda" if all(metric("milestone_cuda", str(step), "effective_rank", "full").get("n_seeds") == "3"
                                for step in (564, 2822, 5645)) else "cpu"
    family = f"milestone_{environment}"
    if metric(family, "564", "effective_rank", "full"):
        notes += [f"### Saved checkpoints · {environment.upper()} evaluation", "",
                  "| Step | Arm | Seeds | Effective rank | Illegal-turn mass (%) | Three-turn accuracy (%) | Held-out NTP loss | Smooth L1 | KL |",
                  "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for step in (564, 2822, 5645):
            for arm in ("gpt", "full"):
                chosen = [metric(family, str(step), key, arm) for key in
                          ("effective_rank", "illegal_pct", "three_turn_accuracy_pct",
                           "next_token_loss", "mse_loss", "kl_loss")]
                values = " | ".join(val(r, digits=2 if j < 3 else 4) for j, r in enumerate(chosen))
                notes.append(f"| {step:,} | {labels[arm]} | {chosen[0].get('n_seeds', '0')} | {values} |")
        notes += [""]
else:
    notes += ["The milestone files at steps 564, 2,822 and 5,645 were confirmed for the reference checkpoints. Their re-evaluation is pending in this snapshot.", ""]

notes += [
    "## P2 · Geometry and navigation",
    "",
    "| Pair type | Metric | Mean NTP | Mean full NextLat | Paired difference [95% case interval] |",
    "| --- | --- | ---: | ---: | --- |",
]
for kind in ("same", "different"):
    for k, pretty in [("cosine", "Cosine distance"), ("js_nats", "Jensen–Shannon divergence (nats)")]:
        a, b = [metric("geometry", kind, k, model) for model in ("gpt", "full")]
        notes.append(f"| {kind.capitalize()} intersection | {pretty} | {val(a, digits=4)} | {val(b, digits=4)} | "
                     f"{val(b, 'paired_seed_mean', 4, True)} {ci(b, 4)} |")
notes += [""]
a, b = [metric("geometry", "same", "strict_sequence_compression", arm) for arm in ("gpt", "full")]
if a.get("mean") and b.get("mean"):
    ap, bp = 100 * float(a["mean"]), 100 * float(b["mean"])
    notes += [f"The strict sampled sequence-compression rate is {ap:.2f}% for NTP and {bp:.2f}% for full NextLat. "
              "This endpoint provides little resolution at the current scale.", ""]
oracle_families = [f for f in ("oracle", "oracle_cpu")
                   if any(metric(f, c, "strict_success_pct", "full").get("paired_seed_mean")
                          for c in cohorts)]
for oracle_family in oracle_families:
    engine = "GPU BF16" if oracle_family == "oracle" else "CPU FP32"
    notes += [f"### Oracle-masked navigation · {engine}", "",
              "| Cohort | Matched seeds | Destination reached (pp) | Destination + EOS (pp) |",
              "| --- | ---: | --- | --- |"]
    for k, label in cohorts.items():
        a, b = [metric(oracle_family, k, m, "full") for m in ("ever_reached_pct", "strict_success_pct")]
        notes.append(f"| {label} | {a.get('bootstrap_seeds', '—')} | {val(a, 'paired_seed_mean', sign=True)} {ci(a)} | "
                     f"{val(b, 'paired_seed_mean', sign=True)} {ci(b)} |")
    notes += [""]
if oracle_families:
    notes += ["The oracle mask supplies graph legality and preserves the greedy preference among allowed actions. "
              "Strict success requires EOS at the goal within the shared budget.", ""]
else:
    notes += ["Matched oracle rollout results are pending in this snapshot.", ""]

notes += [
    "## Interpretation of uncertainty",
    "",
    "Intervals in brackets are paired bootstrap intervals conditional on the available trained seeds. They describe route or pair sampling, and the two directions of a matched turn case stay together. The sample standard deviations across model seeds and individual seed results are in the data tables. Cells with fewer than three seeds are provisional.",
    "",
    "[Objectives by seed](tables/objectives-by-seed.csv) · [Routes by seed](tables/routes-by-seed.csv) · "
    "[All paired estimates](tables/matched-comparisons.csv) · [Reproducibility](REPRODUCIBILITY.md)",
]
(out / "RESULTS.md").write_text("\n".join(notes) + "\n")
