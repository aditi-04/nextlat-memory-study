# NextLat Memory Study

This repository contains the Path-Star baseline, delayed-memory experiments,
Aditi's grid generalization study, and our Manhattan taxi-route experiments.

- [Project reports and PDFs](research/README.md#reports)
- [Manhattan results and figures](research/manhattan/30-run-evidence/RESULTS.md)
- [Verified Manhattan report draft](research/manhattan/diagnostics/Manhattan_Verified_Results_Draft.pdf)
- [Aditi's grid generalization report](GENERALIZATION_EXPERIMENT_REPORT.pdf)

The Manhattan archive covers all 30 training runs across ten configurations
and three matched seeds. Full NextLat lowered effective rank from 205.28 to
123.88 and three-turn discrimination accuracy from 86.81% to 84.85%.
The 0.05× condition lowered rank to 198.95 with little observed change on
the five CPU route cohorts. The layerwise rank and adjusted repeated-destination
estimates are pending retrieval from NYU.

## Code organization

- [`baseline/`](baseline/) — pinned NTP/NextLat baseline runner and baseline notes.
- [`memory/`](memory/) — delayed-memory task, controls, probes, and runners.
- [`generalization/`](generalization/) — held-out grid start/goal generalization.
- [`manhattan/`](manhattan/) — taxi-route training, compression, legality, and generalization evaluations.
- [`notebooks/`](notebooks/) — baseline, memory, and generalization walkthroughs.
- [`upstream/`](upstream/) — pinned official NextLat implementation.

Experiment runners default to automatic device selection: CUDA, then Apple MPS,
then CPU. Override with `--device cpu`, `--device cuda`, or `--device mps`.
MPS runs use PyTorch's CPU fallback for unsupported operators; this can reduce
performance compared with native MPS execution.

We compare standard next-token prediction (NTP) with NextLat to study how well
Transformers retain useful information from earlier in a sequence.

## What we test

- **Published baseline:** Path-Star G(5,5), using the official NextLat code.
- **Our experiment:** four red/blue cues, random distractors, and a later query
  asking for one cue. Probes test which cues can be recovered from a single
  hidden state before the query arrives.

Our memory study has 24 models across two objectives, two training-delay
schedules, two supervision settings, and three seeds. Each model receives
192,000 sequence presentations: 6,000 updates with batch size 32.

## Path-Star and delayed-memory results

On Path-Star, sampled full-path accuracy was **18.625% for NTP** and
**98.630% for NextLat** in one matched seed.

For the four-cue task below, models train on delays 4–16 with response
supervision and are evaluated at delay 64:

| Metric | NTP | NextLat |
|---|---:|---:|
| Affine cue probe | 56.3% ± 4.0% | 83.4% ± 11.3% |
| Ridge cue probe | 55.5% ± 6.0% | 86.4% ± 11.0% |
| Linear CE cue probe | 57.0% ± 6.0% | 82.7% ± 7.1% |
| Native answer accuracy | 60.3% ± 12.8% | 79.9% ± 4.5% |

Values are mean ± sample SD across three seeds. Cue-probe chance is 50%.
These preliminary results support useful memory preservation in this setting.
They do not establish harmful compression or a universal NextLat advantage:
NTP has higher native answer accuracy at delays 24, 32 and 48.

The latest local reproduction agrees with the workbook on native recall,
Ridge, and CE in the primary condition, but its affine OLS values differ.
Resolve this discrepancy before treating the OLS values as final; see the
[formatted experiment report](docs/MEMORY_STUDY_REPORT.md).

## Setup

Use Python 3.12:

```sh
git clone --recurse-submodules https://github.com/aditi-04/nextlat-memory-study.git
cd nextlat-memory-study
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The official NextLat dependency is pinned in `upstream/`. For Path-Star
cross-topology generalization, apply the included compatibility patch to the
upstream submodule:

```sh
git -C upstream apply ../patches/pathstar-multidataloader.patch
```

## Run

Short four-cue pipeline check:

```sh
python -m memory.experiment --config configs/memory_four_cue_smoke.json --out runs/four_cue_smoke
```

Verify the recorded results:

```sh
python scripts/verify_recorded_results.py
```

## More details

- [Methods, tests, and full reproduction commands](docs/REPRODUCING.md)
- [Baseline validation notebook](notebooks/baseline_validation.ipynb)
- [Memory experiment notebook](notebooks/memory_experiment.ipynb)
- [Generalization experiment notebook](notebooks/generalization_experiment.ipynb)
- [Detailed results and limitations](docs/MEMORY_STUDY_REPORT.md)
- [Recorded experiment files](results/README.md)
- [Source attribution](THIRD_PARTY_NOTICES.md)

The analysis is exploratory: test data had previously been examined, training
was extended uniformly from 2,000 to 6,000 updates, and some conditions did not
fully learn the training task. Checkpoints and generated datasets are kept out
of Git. See the linked documents for the complete experimental record.
