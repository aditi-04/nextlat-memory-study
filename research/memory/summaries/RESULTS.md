# Initial controlled-memory results

**Aditi & Sushanth — Science of Deep Learning**

Completed 3 paired CPU seeds: [1234, 1235, 1236]. Each model has 2 layers, width 128, 400 optimization steps and batch 32. Training delays are [4, 8, 16]. NextLat uses lambda=1.0, horizon 3, projection factor 0.5.

These are our new memory experiments using the pinned official models. The long cluster Path-Star runs are separate. Both models share initialization and data within each seed. Tests use held-out noise families; probes train on their own disjoint families.

Entries are mean ± sample standard deviation across training seeds, not confidence intervals. Full-vocabulary and restricted two-answer accuracy are kept separate to expose token-type/readout failures.

| Model | Delay | Full-vocabulary recall | Two-answer recall | Cue probe before query | Cue probe at query |
|---|---:|---:|---:|---:|---:|
| gpt | 4 | 100.0% ± 0.0% | 100.0% ± 0.0% | 99.1% ± 1.6% | 100.0% ± 0.0% |
| gpt | 8 | 100.0% ± 0.0% | 100.0% ± 0.0% | 99.7% ± 0.5% | 100.0% ± 0.0% |
| gpt | 12 | 100.0% ± 0.0% | 100.0% ± 0.0% | 50.0% ± 0.0% | 100.0% ± 0.0% |
| gpt | 16 | 100.0% ± 0.0% | 100.0% ± 0.0% | 99.2% ± 1.4% | 100.0% ± 0.0% |
| gpt | 32 | 32.8% ± 56.8% | 83.3% ± 28.9% | 56.2% ± 10.8% | 83.3% ± 28.9% |
| gpt | 64 | 7.9% ± 13.8% | 65.6% ± 27.1% | 74.1% ± 23.5% | 50.4% ± 0.7% |
| nextlat | 4 | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% |
| nextlat | 8 | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% |
| nextlat | 12 | 100.0% ± 0.0% | 100.0% ± 0.0% | 83.3% ± 28.9% | 100.0% ± 0.0% |
| nextlat | 16 | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% |
| nextlat | 32 | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% |
| nextlat | 64 | 66.7% ± 57.7% | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% |

## Interpretation and next experiments

Compare pre-query accessibility with full-attention recall; successful output can rely on retrieving the original cue. Compare restricted and unrestricted outputs before interpreting long-delay errors as forgetting. A linear probe is a limited decoder, and poor latent rollouts may reflect dynamics drift. These short runs establish a working experimental method; they do not establish a general compression–memory tradeoff.

Next: sweep auxiliary weight (0.1, 1, 10) at fixed predictor width and matched seeds, then predictor hidden width (128, 256, 512) at fixed weight. Reuse the NTP seed controls. Check longer training and intermediate delays around each transition before making claims about capacity or memory. Add a state-combination environment after this first study.

Raw per-seed metrics and paired differences are in aggregate.json/per_seed.csv. Each run saves frozen probes, hidden states, geometry, latent rollouts and the final checkpoint.

![Three-seed comparison](comparison.png)
