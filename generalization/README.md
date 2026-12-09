# Generalization Study

This folder contains the held-out 4x4 grid start/goal generalization experiment.

Canonical entry point:

- `grid_generalization.py`

The study compares matched NTP and NextLat models on hash-separated unseen
start/goal pairs. It records answer accuracy across delays and frozen-state
linear probe accuracy.

Run a plan without training:

```bash
python -m generalization.grid_generalization --out runs/generalization --plan-only
```
