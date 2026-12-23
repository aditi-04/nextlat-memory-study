# NextLat Memory Study

Can a Transformer compress its history while keeping the information it needs
to make decisions? We compare next-token prediction (NTP) with NextLat on
delayed cue recall, grid generalization, and Manhattan taxi routes. We use
Path-Star to check the published implementation.

**[Read the final report](https://ced3-han.github.io/SDL26Fall-FinalProject/blog/2026/sc12712-nextlat-compression/)**

On Manhattan routes, NextLat lowered effective rank from 205.28 to 123.88.
A linear probe could still recover turn legality, while the model's own
fourth-turn ranking accuracy fell from 86.81% to 84.85% on matched route pairs.

## Code and results

- [Path-Star baseline](baseline/) and [delayed cue recall](memory/)
- [Grid generalization](generalization/) and its [experiment report](GENERALIZATION_EXPERIMENT_REPORT.pdf)
- [Manhattan experiments](manhattan/) and [30-run results](research/manhattan/30-run-evidence/RESULTS.md)

## Reproduce the experiments

Clone with submodules and install the dependencies using Python 3.12.

```sh
git clone --recurse-submodules https://github.com/aditi-04/nextlat-memory-study.git
cd nextlat-memory-study
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

See the [reproduction guide](docs/REPRODUCING.md) for experiment commands.
