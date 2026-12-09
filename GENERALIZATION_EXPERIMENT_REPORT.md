# NextLat Generalization Experiments

## Executive summary

This report covers the latest completed 4x4 grid held-out-pair generalization study in `runs/notebook_generalization_20261202_030420_154182/`. It compares GPT/NTP and NextLat across three matched seeds and seven delay values.

At the primary evaluation delay of 64, GPT/NTP reached **74.38%** mean held-out-pair accuracy and NextLat reached **74.25%**. The matched NextLat-minus-GPT difference was **-0.13 percentage points** (sample SD 4.20 pp). The models are effectively tied at this delay; three seeds do not support a reliable advantage for either model.

All six runs failed the preregistered 95% in-distribution validation gate. The experiment completed, but the models had not reached the target training accuracy. Treat the test results as exploratory rather than as a clean comparison of generalization ability.

The reported NextLat values come from the corrected evaluator, which applies the language-model output head to the final hidden state. Earlier runs reporting 0% NextLat accuracy used the incorrect evaluator and are not included here.

## Experiment design

The task is to predict the shortest-policy next action from a start and goal on a 4x4 grid. The action classes are north, east, south, west, and stay. Data are split by a hash of the start/goal pair so probe-fit and test pairs are held out from training.

| Setting | Value |
|---|---|
| Grid | 4x4 |
| Seeds | 1601, 1602, 1603 |
| Training budget | 2,000 steps per run |
| Training delays | 4, 8, 16 |
| Evaluation delays | 4, 8, 16, 24, 32, 48, 64 |
| Test examples | 1,024 per delay and seed |
| Architecture | 2 layers, 4 attention heads, width 128 |
| Optimizer settings | Learning rate 0.0005, weight decay 0.1 |
| GPT/NTP auxiliary losses | Disabled |
| NextLat auxiliary, MSE, and KL losses | 1.0 each |

The in-distribution gate requires at least 95% validation answer accuracy at every training delay.

## Held-out-pair results

Values below are mean accuracy across the three seeds; `+/-` is the sample standard deviation across seeds, in percentage points.

| Delay | GPT/NTP | NextLat |
|---:|---:|---:|
| 4 | 74.32% +/- 5.37 pp | 75.81% +/- 0.64 pp |
| 8 | 75.55% +/- 6.35 pp | 77.25% +/- 1.52 pp |
| 16 | 74.61% +/- 4.91 pp | 76.37% +/- 0.54 pp |
| 24 | 74.77% +/- 6.88 pp | 76.82% +/- 0.60 pp |
| 32 | 76.11% +/- 3.95 pp | 76.17% +/- 0.26 pp |
| 48 | 75.91% +/- 1.94 pp | 76.66% +/- 0.83 pp |
| 64 | 74.38% +/- 2.90 pp | 74.25% +/- 5.21 pp |

At delay 64, the matched seed differences (NextLat minus GPT/NTP) were +4.00, 0.00, and -4.39 pp. The near-zero average difference and the change in direction across seeds indicate no consistent winner.

## In-distribution validation gate

Every model/seed run completed, but none reached 95% validation accuracy at every training delay.

| Model | Seed | Delay 4 | Delay 8 | Delay 16 | Gate |
|---|---:|---:|---:|---:|---|
| GPT/NTP | 1601 | 79.79% | 79.88% | 78.81% | Failed |
| GPT/NTP | 1602 | 77.25% | 75.68% | 76.66% | Failed |
| GPT/NTP | 1603 | 65.33% | 65.82% | 68.65% | Failed |
| NextLat | 1601 | 71.19% | 71.68% | 70.70% | Failed |
| NextLat | 1602 | 75.68% | 75.39% | 75.78% | Failed |
| NextLat | 1603 | 68.65% | 69.34% | 72.36% | Failed |

Validation accuracy ranged from 65.33% to 79.88% for GPT/NTP and 68.65% to 75.78% for NextLat. Since neither model passed the learning gate, held-out accuracy should not be interpreted as a definitive generalization comparison.

## Interpretation and caveats

1. **The primary comparison is a tie.** At delay 64, the average difference is negligible relative to seed variability.
2. **NextLat is modestly higher at several intermediate delays**, but this is descriptive only: there are three seeds, and the gate failed for every run.
3. **Probes are not the answer metric.** Hidden-state probes in the per-seed CSV measure linear decodability from representations. They do not replace the model's direct next-action accuracy.
4. **The corrected evaluator was used for this run.** The run plan records the fixed `memory/followup_utils.py` hash `0775399e7261d8f7e827a26bbe869b1dbbd9081c116519b510ece9213bca5518`.
5. **Do not combine this grid study with Path-Star results.** They are separate tasks and use separate runners.

## Other experiment status

- **Path-Star paper-dataset study:** The user reported that the latest full run was still running. Its partial output is not a final result and is excluded from the grid accuracy tables. Wait for the run to finish and verify its final evaluation outputs before adding Path-Star conclusions.
- **Manhattan paper-dataset study:** No completed Manhattan run is represented in the outputs reviewed for this report; it is not included in the quantitative results above.

## Files to inspect

- `generalization_primary.json`: primary delay-64 summary and matched-seed difference.
- `generalization_per_seed.csv`: per-seed, per-delay accuracy and probe metrics.
- `generalization_rows.csv`: long-form copy of the per-seed rows.
- `plan.json`: experiment settings and source hashes.
- `grid4_gpt/` and `grid4_nextlat/`: per-seed model outputs, configurations, and training logs.

These files are in `runs/notebook_generalization_20261202_030420_154182/`.
