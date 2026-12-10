# Research archive

Aditi and Sushanth · CSCI-GA.3033 The Science of Deep Learning · Fall 2026

## Reports

| Stage | PDF |
| --- | --- |
| Initial project proposal | [Belief-state compression proposal](reports/Initial_Compression_Proposal.pdf) |
| Course proposal | [Submission PDF](reports/Submission_Proposal.pdf) · [Expanded proposal](reports/SDL_Project_Proposal.pdf) |
| Midterm | [Corrected check-in](reports/Midterm_Check_In.pdf) · [LaTeX source](reports/midterm-source/main.tex) |
| Grid generalization | [Aditi's report](../GENERALIZATION_EXPERIMENT_REPORT.pdf) |
| Manhattan initial evaluation | [Route compression and legality](reports/Manhattan_Initial_Results.pdf) |
| Manhattan rank and continuations | [Rank and continuation results](reports/Manhattan_Rank_and_Continuation_Results.pdf) |
| Manhattan probes | [Compression follow-up](reports/Manhattan_Compression_Followup.pdf) |
| Manhattan readout and interventions | [Illegal-turn follow-up](reports/Manhattan_Illegal_Turns_Followup.pdf) |
| Manhattan final analysis | [Verified results draft](manhattan/diagnostics/Manhattan_Verified_Results_Draft.pdf) |
| NextLat paper cross-check | [Annotated cross-check](path-star/paper-crosscheck/nextlat-paper-crosscheck.pdf) |

## Results and code

| Experiment | Evidence | Code |
| --- | --- | --- |
| Published Path-Star baseline | [Recorded runs](../results/pathstar/) · [Cluster validation](path-star/cluster-validation/STATUS.md) | [Single-GPU reproduction](../run_pathstar.py) · [Baseline package](../baseline/) |
| Four-cue memory | [2,000-step runs](../results/controls_2000/) · [6,000-step runs](../results/controls_6000/) · [Probe records](../results/probes_midterm/) | [Memory experiments](../memory/) |
| Memory supervision and readout | [GPU progress](memory/gpu_supervision_progress/) · [CPU head refits](../results/readout_refit_cpu/) · [Capacity follow-up](memory/proposal-followup/) | [Run notes](../docs/GPU_SUPERVISION_STUDY.md) |
| Grid generalization | [Experiment report](../GENERALIZATION_EXPERIMENT_REPORT.md) | [Grid runner](../generalization/) · [Notebook](../notebooks/generalization_experiment.ipynb) |
| Manhattan objective sweep, route transfer, calibration, navigation, and checkpoints | [Results](manhattan/30-run-evidence/RESULTS.md) · [Per-seed tables and intervals](manhattan/30-run-evidence/tables/) · [Figures](manhattan/30-run-evidence/figures/) · [Raw metrics](manhattan/30-run-evidence/raw/) | [Training and evaluation](../manhattan/) · [Reproduction notes](manhattan/30-run-evidence/REPRODUCIBILITY.md) |
| Manhattan suffix floor and geometry | [Tables](manhattan/diagnostics/tables/) · [Figures](manhattan/diagnostics/figures/) · [Audit scripts](manhattan/diagnostics/source/) | [Protocol and provenance](manhattan/diagnostics/REPRODUCIBILITY.md) |

All 30 Manhattan runs have a final objective record and CPU milestone evaluations.
The [coverage table](manhattan/30-run-evidence/tables/coverage.csv) records the
coverage of individual CPU and GPU evaluations. The suffix and original-panel
geometry results are verified. The controlled layerwise rank comparison and
adjusted repeated-destination outputs await retrieval from NYU. The report is
labeled a draft. Earlier follow-up reports summarize their interventions without
claiming that all of the underlying cluster outputs are in this archive.

The Git archive contains project reports, evaluation code, configs, figures,
and recorded metrics. The original model weights and generated training
datasets are cluster artifacts. The official NextLat implementation is pinned
as a Git submodule. Manhattan jobs use the [published dataset and route
files](https://github.com/keyonvafa/world-model-evaluation) described in the
reproduction notes.

## Rebuild the Manhattan tables and figures

From the repository root with Python 3.12, initialize the upstream submodule
and install `manhattan/requirements.txt`. The commands below use the saved
metrics and do not launch training.

```sh
git submodule update --init --recursive
python -m pip install -r manhattan/requirements.txt
python -m manhattan.final_report \
  --raw research/manhattan/30-run-evidence/raw \
  --out /tmp/nextlat-manhattan-report
```

The [diagnostic protocol](manhattan/diagnostics/REPRODUCIBILITY.md) documents
the common samples, threshold grid, and bootstrap procedure. Paired route
intervals condition on the saved weights. Variation across training seeds is
reported separately.
