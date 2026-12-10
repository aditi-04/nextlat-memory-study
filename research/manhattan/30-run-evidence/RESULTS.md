# Manhattan final-report evidence

## Completed low-weight sweep

Across the three matched seeds, 0.05× lowered effective rank from 205.28 to 198.95. Its illegal-turn probability and destination-reach differences from NTP were small on the five CPU route cohorts, with each paired route-bootstrap interval including zero. The same illegal-turn result held in the GPU replay. These intervals describe the tested routes conditional on the trained seeds.

At 0.10×, effective rank fell to 191.01. Its ordinary illegal-turn probability was 10.46% versus 10.59% for NTP, while GPU route-cohort illegal-turn mass increased by 0.27–0.52 percentage points. These results support modest compression at 0.05× with little observed behavioral change. A consistent navigation gain over NTP remains unestablished.

## Coverage

| Experiment | Verified model–seed records |
| --- | ---: |
| Objective results | 30/30 |
| Native route rollout summary | 29/30 |
| Native route rollout case records | 29/30 |
| CPU teacher-forced calibration | 30/30 |
| CPU native rollout replay | 30/30 |
| CPU oracle rollout replay | 6/6 reference |
| GPU calibration and geometry diagnostics | 29/30 |
| Saved-checkpoint trajectories | 22/30 GPU, 30/30 CPU |

See the [coverage table](tables/coverage.csv) for the exact missing cells.

## P0 · Objective sweep

| Condition | Seeds | Effective rank | Ordinary illegal-turn mass (%) | Three-turn accuracy (%) | Three-turn difference vs NTP (pp, 95% paired case interval) |
| --- | ---: | ---: | ---: | ---: | --- |
| NTP | 3 | 205.28 | 10.59 | 86.81 | — |
| 0.05× | 3 | 198.95 | 10.45 | 86.72 | -0.09 [-1.13, 0.91] |
| 0.10× | 3 | 191.01 | 10.46 | 86.72 | -0.09 [-1.22, 1.04] |
| 0.25× | 3 | 173.92 | 10.65 | 85.94 | -0.87 [-2.17, 0.39] |
| 0.50× | 3 | 149.17 | 11.05 | 84.85 | -1.95 [-3.30, -0.65] |
| Full NextLat | 3 | 123.88 | 11.77 | 84.85 | -1.95 [-3.43, -0.52] |
| 2.00× | 3 | 108.46 | 12.96 | 83.68 | -3.12 [-4.60, -1.69] |
| Smooth L1 only | 3 | 127.23 | 11.34 | 84.38 | -2.43 [-3.95, -1.00] |
| KL only | 3 | 215.41 | 10.70 | 87.02 | +0.22 [-1.00, 1.43] |
| MTP | 3 | 198.24 | 10.77 | 85.72 | -1.09 [-2.56, 0.39] |

Differences use the NTP run with the same seed. The ordinary test and the three-turn stress test use different inputs from the route-policy cohorts.

### Route transfer · full NextLat minus matched NTP

| Cohort | Seeds | Illegal-turn mass (pp) | Top-1 legality (pp) | Destination reached (pp) | Destination + EOS (pp) |
| --- | ---: | --- | --- | --- | --- |
| Random walk | 3 | +1.33 [1.02, 1.66] | -0.60 [-1.30, 0.07] | -1.63 [-2.83, -0.43] | -0.20 [-0.57, 0.13] |
| Shortest hops | 3 | +1.16 [0.81, 1.52] | +0.30 [-0.43, 1.03] | -1.17 [-2.53, 0.20] | -0.27 [-0.77, 0.27] |
| Perturbed hops | 3 | +1.39 [1.02, 1.74] | -0.27 [-1.03, 0.50] | -2.90 [-4.33, -1.47] | -0.53 [-1.13, 0.07] |
| Published shortest | 3 | +0.99 [0.63, 1.36] | -0.23 [-1.00, 0.53] | -0.37 [-1.27, 0.50] | -0.13 [-0.33, 0.07] |
| Published noisy | 3 | +1.32 [0.97, 1.69] | -0.60 [-1.40, 0.17] | +0.17 [-0.37, 0.70] | +0.03 [0.00, 0.10] |

### CPU native navigation · full NextLat minus matched NTP

| Cohort | Matched seeds | Illegal-turn mass (pp) | Top-1 legality (pp) | Destination reached (pp) | Destination + EOS (pp) |
| --- | ---: | --- | --- | --- | --- |
| Random walk | 3 | +1.32 [1.01, 1.65] | -0.87 [-1.60, -0.20] | -1.67 [-2.87, -0.47] | -0.27 [-0.67, 0.13] |
| Shortest hops | 3 | +1.15 [0.80, 1.50] | +0.10 [-0.63, 0.87] | -1.00 [-2.33, 0.30] | -0.47 [-0.97, 0.03] |
| Perturbed hops | 3 | +1.38 [1.02, 1.74] | -0.43 [-1.20, 0.30] | -2.20 [-3.63, -0.77] | -0.47 [-0.93, 0.03] |
| Published shortest | 3 | +1.01 [0.65, 1.38] | -0.10 [-0.83, 0.63] | +0.10 [-0.80, 0.97] | -0.10 [-0.30, 0.13] |
| Published noisy | 3 | +1.33 [0.97, 1.69] | -0.60 [-1.37, 0.17] | -0.63 [-1.27, -0.03] | +0.03 [0.00, 0.10] |

The additional conditions appear in the long-form [matched comparison table](tables/matched-comparisons.csv). The CPU teacher-forced replay contains legality and probability estimates for the identical input cases. Destination measures require a native rollout record.

## P1 · Calibration and training progress

### GPU BF16 calibration replay · full NextLat minus matched NTP

| Cohort | Seeds | Raw illegal-turn gap (pp) | Calibrated gap (pp) | Raw turn entropy gap (nats) | Calibrated gap (nats) |
| --- | ---: | --- | --- | ---: | ---: |
| Random walk | 3 | +1.33 [1.02, 1.66] | +1.02 [0.71, 1.35] | +0.025 | +0.013 |
| Shortest hops | 3 | +1.16 [0.81, 1.52] | +0.76 [0.40, 1.11] | +0.028 | +0.013 |
| Perturbed hops | 3 | +1.39 [1.02, 1.74] | +0.96 [0.59, 1.32] | +0.030 | +0.015 |
| Published shortest | 3 | +0.99 [0.63, 1.36] | +0.49 [0.12, 0.87] | +0.025 | +0.008 |
| Published noisy | 3 | +1.32 [0.97, 1.69] | +0.86 [0.49, 1.23] | +0.030 | +0.014 |

### CPU FP32 calibration replay · full NextLat minus matched NTP

| Cohort | Seeds | Raw illegal-turn gap (pp) | Calibrated gap (pp) | Raw turn entropy gap (nats) | Calibrated gap (nats) |
| --- | ---: | --- | --- | ---: | ---: |
| Random walk | 3 | +1.32 [1.01, 1.65] | +1.01 [0.70, 1.34] | +0.025 | +0.013 |
| Shortest hops | 3 | +1.15 [0.80, 1.50] | +0.75 [0.39, 1.10] | +0.028 | +0.013 |
| Perturbed hops | 3 | +1.38 [1.02, 1.74] | +0.96 [0.59, 1.32] | +0.030 | +0.015 |
| Published shortest | 3 | +1.01 [0.65, 1.38] | +0.51 [0.15, 0.89] | +0.025 | +0.008 |
| Published noisy | 3 | +1.33 [0.97, 1.69] | +0.86 [0.50, 1.23] | +0.031 | +0.014 |

Temperatures were fitted on the separate random-walk split. The gap after recalibration measures sensitivity to score sharpness. It does not identify the training-time mechanism. Argmax legality is unaffected by a positive scalar temperature.

The [milestone table](tables/training-milestones.csv) contains the measured rank, held-out losses and legality at saved steps for each inference precision.

### Saved checkpoints · CUDA evaluation

| Step | Arm | Seeds | Effective rank | Illegal-turn mass (%) | Three-turn accuracy (%) | Held-out NTP loss | Smooth L1 | KL |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 564 | NTP | 3 | 159.71 | 33.94 | 65.32 | 1.6780 | — | — |
| 564 | Full NextLat | 3 | 75.34 | 34.32 | 60.81 | 1.6943 | 0.0335 | 0.1175 |
| 2,822 | NTP | 3 | 189.13 | 17.57 | 78.21 | 1.3423 | — | — |
| 2,822 | Full NextLat | 3 | 111.95 | 18.99 | 77.47 | 1.3694 | 0.0728 | 0.2692 |
| 5,645 | NTP | 3 | 205.28 | 10.59 | 86.81 | 1.2217 | — | — |
| 5,645 | Full NextLat | 3 | 123.88 | 11.77 | 84.85 | 1.2377 | 0.0732 | 0.2641 |

## P2 · Geometry and navigation

| Pair type | Metric | Mean NTP | Mean full NextLat | Paired difference [95% case interval] |
| --- | --- | ---: | ---: | --- |
| Same intersection | Cosine distance | 0.1104 | 0.0568 | -0.0537 [-0.0600, -0.0475] |
| Same intersection | Jensen–Shannon divergence (nats) | 0.0409 | 0.0445 | +0.0036 [-0.0007, 0.0083] |
| Different intersection | Cosine distance | 0.2963 | 0.1990 | -0.0974 [-0.1087, -0.0865] |
| Different intersection | Jensen–Shannon divergence (nats) | 0.2014 | 0.1910 | -0.0105 [-0.0178, -0.0032] |

The strict sampled sequence-compression rate is 0.33% for NTP and 0.33% for full NextLat. This endpoint provides little resolution at the current scale.

### Oracle-masked navigation · GPU BF16

| Cohort | Matched seeds | Destination reached (pp) | Destination + EOS (pp) |
| --- | ---: | --- | --- |
| Random walk | 3 | -3.23 [-5.20, -1.30] | -0.70 [-1.77, 0.37] |
| Shortest hops | 3 | -2.23 [-4.10, -0.30] | -1.23 [-2.33, -0.17] |
| Perturbed hops | 3 | -3.23 [-5.10, -1.30] | -0.67 [-1.73, 0.40] |
| Published shortest | 3 | -2.00 [-3.47, -0.50] | +0.03 [-0.73, 0.80] |
| Published noisy | 3 | -0.07 [-1.50, 1.30] | +0.70 [0.13, 1.30] |

### Oracle-masked navigation · CPU FP32

| Cohort | Matched seeds | Destination reached (pp) | Destination + EOS (pp) |
| --- | ---: | --- | --- |
| Random walk | 3 | -3.83 [-5.77, -1.90] | -0.40 [-1.43, 0.63] |
| Shortest hops | 3 | -1.73 [-3.57, 0.13] | -1.07 [-2.17, 0.03] |
| Perturbed hops | 3 | -2.63 [-4.47, -0.77] | +0.00 [-1.07, 1.10] |
| Published shortest | 3 | -1.20 [-2.73, 0.37] | +0.23 [-0.53, 1.00] |
| Published noisy | 3 | -1.17 [-2.57, 0.17] | +0.37 [-0.17, 0.93] |

The oracle mask supplies graph legality and preserves the greedy preference among allowed actions. Strict success requires EOS at the goal within the shared budget.

## Interpretation of uncertainty

Intervals in brackets are paired bootstrap intervals conditional on the available trained seeds. They describe route or pair sampling, and the two directions of a matched turn case stay together. The sample standard deviations across model seeds and individual seed results are in the data tables. Cells with fewer than three seeds are provisional.

[Objectives by seed](tables/objectives-by-seed.csv) · [Routes by seed](tables/routes-by-seed.csv) · [All paired estimates](tables/matched-comparisons.csv) · [Reproducibility](REPRODUCIBILITY.md)
