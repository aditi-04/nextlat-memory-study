# Baseline

This folder contains the baseline runner entry point:

- `run_pathstar.py` runs the pinned official NTP and NextLat implementations.
- `../upstream/` remains the pinned official NextLat source checkout.

Run:

```bash
python baseline/run_pathstar.py --algorithm gpt --out runs/pathstar_gpt_smoke
python baseline/run_pathstar.py --algorithm nextlat --out runs/pathstar_nextlat_smoke
```

The default `--device auto` selects CUDA, then Apple MPS, then CPU. Choose a
specific backend with `--device cuda`, `--device mps`, or `--device cpu`.
BF16 mixed precision is selected only for CUDA devices that support it; MPS
and CPU use full precision. MPS enables PyTorch CPU fallback for unsupported
operators, which can reduce performance.
