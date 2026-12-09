# Memory Study

This folder contains the four-cue delayed-recall extension built on top of the
matched NTP and NextLat baselines.

Key entry points:

- `experiment.py`: shared memory runner and evaluation API.
- `task.py`: delayed-cue sequence generation and family-level splits.
- `confirmatory.py`: fresh-seed confirmatory memory study.
- `controls.py`, `extend_controls.py`: factorial 2,000/6,000-update controls.
- `analysis.py`, `probe_report.py`, `published_probes.py`: frozen-state analysis.
- `memory_load.py`, `loss_ablation.py`: follow-up memory studies.
- `cue_tag_counterfactual.py`: fresh matched cue-versus-tag evaluation on the
  existing dense-delay, response-only checkpoints; no backbone retraining.

Run a memory plan without training:

```bash
python -m memory.confirmatory --out runs/confirmatory --plan-only
```

Run the cue-versus-tag counterfactual evaluation on the saved 6,000-step
checkpoints:

```bash
python -m memory.cue_tag_counterfactual \
  --run-root reproduction/notebook_memory_20261115_144226/controls_6000 \
  --out results/cue_tag_counterfactual
```
