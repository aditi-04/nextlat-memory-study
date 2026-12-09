# Methods and reproduction

Run commands from the repository root. Setup and the result table are in the
[top-level README](../README.md).

Training commands default to `--device auto`, which selects CUDA, then Apple
MPS, then CPU. Pass `--device cpu`, `--device mps`, or `--device cuda` to
override. BF16 mixed precision is used only when a compatible CUDA GPU is
available; MPS and CPU use full precision. MPS also enables PyTorch CPU fallback
for operators the MPS backend does not implement, which may reduce performance.

## Data and supervised targets

The published Path-Star benchmark uses a fixed 200,000-example training corpus
and 20,000-example held-out test set. The official prompt mask supervises the
path and EOS. Data generation and sampled autoregressive full-path evaluation
come from the pinned upstream repository.

Our memory extension generates sequences on the fly:

```text
BOS  CUE_1  CUE_2  CUE_3  CUE_4  TAG  DISTRACTORS...  QUERY_INDEX  ANSWER  EOS
```

The cues are binary (red/blue); any of the four can be queried. The nuisance tag
has four values. The query index arrives only after the distractors. A matched
family has eight counterfactual examples varying the queried bit and tag while
holding the other bits, query and distractors fixed. Hash-based split assignment
keeps noise families separate between train, probe fitting, validation and test.
Repeated presentations are not counted as distinct examples.

Sparse training delays are 4,8,16; dense training covers every integer 4–16.
Response supervision applies the official NTP/KL prompt mask to ANSWER and EOS;
context Smooth L1 remains active. Full supervision predicts all eligible tokens.
We cross those factors with NTP/NextLat and three seeds (1237–1239).

## Published baseline

Small local-backend pipeline check (defaults to CUDA, then MPS, then CPU):

```sh
python baseline/run_pathstar.py --algorithm gpt --out runs/pathstar_gpt_smoke
python baseline/run_pathstar.py --algorithm nextlat --out runs/pathstar_nextlat_smoke
```

These defaults are small pilot settings. They do not reproduce the published
scale or the recorded 18.625%/98.630% result. For the recorded scale, allocate a
compatible CUDA GPU (recommended for the paper-scale configuration) and run:

```sh
python prepare_paper.py
python launch_paper.py --algorithm gpt --seed 1234
python launch_paper.py --algorithm nextlat --seed 1234
```

The launcher uses `configs/paper_g5_5.json`, bf16 and gradient accumulation to
reach an effective batch of 512. Our recorded validation is one seed and one
topology. Execution differences from the multi-GPU release are disclosed in the
archived report. Cluster credentials and institution-specific configuration are
not part of this repository.

## Four-cue controls

For a short pipeline check use `configs/memory_four_cue_smoke.json`. To reproduce
the original full factorial procedure:

```sh
python -m memory.controls --out reproduction/controls_2000 --workers 1
python -m memory.extend_controls --source reproduction/controls_2000 --out reproduction/controls_6000 --steps 6000 --workers 1
```

The second command requires completed first-stage runs and continues every cell
uniformly, keeping original checkpoints untouched. Fresh output directories
avoid mixing changed plans or source versions. Checkpoints include model,
optimizer and generator state. The exact-continuation test compares continued
and uninterrupted training parameters and training-stream digests.

The original training extension was motivated by validation failures after initial
test results were visible. Replicating the procedure does not remove that original
exploratory status. A future confirmatory study needs fresh held-out data.

## Frozen probes and causal check

```sh
python -m memory.published_probes --run reproduction/controls_6000 --out reproduction/probes
python -m memory.probe_report --out reproduction/probes
python -m memory.probe_causality_audit --run reproduction/controls_6000 --out reproduction/probes
```

Probe fitting uses 1,024 examples at each of delays 4,8,16 (3,072 total), on
families separate from backbone training and evaluation. Tests have 1,024
examples per delay, in 128 families. We inspect the single state before the query
index, never an answer/EOS input. All four cue bits are decoded independently,
without future-query side information.

- Affine ordinary least squares follows the linear-regression methodology of
  Shai et al., adapted to cue marginals and a four-way nuisance tag.
- Ridge uses fixed alpha=1 as a sensitivity check. Both methods standardize with
  probe-training statistics only; binary outputs are thresholded at 0.5.
- Official NextLat `Probe.linear_probes` modules supply four bias-free binary
  readouts. Targets, fixed L2 and LBFGS settings are adaptations. No backbone
  parameters are trained. Some 200-iteration fits do not reach the requested
  gradient tolerance; those diagnostics remain in the results.
- Twenty fixed shuffled-training-label fits per affine method/site/model permute
  families and rows within each family. True test labels remain unchanged.
- Both residual blocks, their concatenation, token embedding and final norm are
  reported. Concatenation doubles feature dimension; no layer is selected using
  test performance.

Low linear accuracy cannot establish information erasure. The query-perturbation
audit checks that changing a future query cannot change the earlier inspected
state. Native generation retains full causal attention; attention-free NextLat
rollout is separately reported and is not an equal-compute comparison.

## Follow-up experiments

The report's first three next studies have independent, plan-first runners.
Each writes an immutable `plan.json` and source hashes; use a new output
directory if changing the plan. Full runs use a fixed final checkpoint and do
not select checkpoints using test results.

```sh
# Inspect plans without training
python -m memory.confirmatory --out runs/confirmatory --plan-only
python -m memory.loss_ablation --out runs/loss_ablation --plan-only
python -m memory.memory_load --out runs/memory_load --plan-only

# Execute the full default budgets
python -m memory.confirmatory --out runs/confirmatory
python -m memory.loss_ablation --out runs/loss_ablation
python -m memory.memory_load --out runs/memory_load
```

- `memory.confirmatory` uses fresh seeds and the dense, response-supervised
  protocol, with delay-64 native recall declared as the primary outcome.
- `memory.loss_ablation` compares NTP, MSE-only, KL-only, and MSE+KL with
  independent `lambda_mse` and `lambda_kl` settings on matched data streams.
- `memory.memory_load` crosses 4/8/16 cues with training delays 4, 8, 16, 32,
  and 64, evaluates through delay 128, and records the 95% in-distribution
  learning gate for every run.
- `generalization.grid_generalization` trains on a subset of start/goal pairs on a 4x4 grid
  and tests NTP and NextLat on hash-separated unseen pairs. It reports answer
  accuracy across delay lengths and frozen-state probe accuracy.

The [`memory_experiment.ipynb`](../notebooks/memory_experiment.ipynb)
walkthrough covers data generation, family split checks, plan inspection,
and held-out memory evaluation. It does not launch full training by default.

## Generalization prototype

Plan the held-out grid study without training:

```sh
python -m generalization.grid_generalization --out runs/generalization --plan-only
```

Remove `--plan-only` to execute. The generalization script trains on one
hash-separated subset of 4x4 grid start/goal pairs and tests held-out pairs.

Defaults use 2,000 updates, three seeds, and 1,024 probe/test examples. For a
pipeline check, reduce `--steps` and `--examples`; such smoke runs are not
research results. The runners record final-model validation accuracy at every
training delay and report whether all delays meet the 95% learning gate.

## Evidence versus recomputation

The `results/` directory contains original recorded metrics, histories and source
snapshots. Large Transformer checkpoints, probe weights and feature arrays remain
in the original local workspace, rather than Git. To recompute hidden states and
probes on another machine, reproduce training first or obtain those artifacts.
Historical absolute paths in audit JSON are preserved provenance and should not
be used as current runtime paths. Do not overwrite the archived evidence with a
new experiment.
