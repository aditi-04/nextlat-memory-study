# Notebooks

Open these notebooks with the `nextlat-memory-study-main/.venv` Python
environment as the Jupyter kernel. Training cells use that active kernel and
select CUDA, then MPS, then CPU automatically. Training is opt-in: set the
corresponding `RUN_*` flag to `True` before running its cell.

## Terminal scripts

Each notebook also has a Python script that runs its setup and validation cells
from the terminal.

From the project root, activate the existing virtual environment:

```sh
cd nextlat-memory-study-main
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Then run an individual notebook script:

```sh
python notebooks/baseline_validation.py
python notebooks/memory_experiment.py
python notebooks/generalization_experiment.py
python notebooks/paper_dataset_experiments.py
```

These scripts do not launch training or generate/download datasets by default.
To run an experiment, set the corresponding `RUN_*` or `PREPARE_*` flag near
the relevant section of the script to `True` before executing it. Full runs
can require substantial compute and storage.

## Command-line parameters

The exported `.py` notebook scripts use `RUN_*` and `PREPARE_*` variables rather
than command-line arguments. Edit those variables in the script before running
it.

The standalone experiment runners accept parameters. Common examples:

```sh
# Inspect a plan without training
python -m memory.confirmatory --out runs/confirmatory --plan-only
python -m generalization.grid_generalization --out runs/generalization --plan-only

# Customize the training budget and output device
python -m memory.confirmatory --out runs/confirmatory --steps 1000 --examples 256 --device cpu
python -m generalization.grid_generalization --out runs/generalization --steps 1000 --examples 256 --device cpu

# Run specific seeds
python -m memory.confirmatory --out runs/confirmatory --seeds 1240 1241 1242 --device cpu
```

Shared parameters include `--out`, `--steps`, `--seeds`, `--examples`, and
`--device` (`auto`, `cpu`, `cuda`, or `mps`). `--plan-only` prints or writes the
plan without launching training. `--workers` controls the number of independent
processes for supported study runners.

- `baseline_validation.ipynb`: upstream pinning, recorded-evidence verification,
  repository tests, and an opt-in NTP/NextLat smoke run.
- `memory_experiment.ipynb`: delayed-cue retrieval task, family splits,
  confirmatory plan, optional smoke run, and full study runner.
- `generalization_experiment.ipynb`: held-out 4x4 start/goal pairs, generalization
  plan, optional smoke run, and full study runner.
- `paper_dataset_experiments.ipynb`: native-task memory probes and
  generalization on the published Path-Star and Manhattan benchmarks. Dataset
  generation, downloads, training, and probes are opt-in. It uses the official
  upstream trainer; install `upstream/requirements.txt` in the selected kernel
  if its preflight check reports missing packages.
