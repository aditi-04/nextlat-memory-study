# When Does Next-Latent Compression Help?

**Aditi and Sushanth**  
CSCI-GA.3033 · The Science of Deep Learning · Fall 2026

## Abstract

Next-Latent Prediction (NextLat) adds a training loss that predicts a Transformer’s future hidden states. We study whether the compact representations this objective produces preserve the information needed for Manhattan taxi navigation. Using the published random-walk dataset, we compare next-token prediction (NTP), NextLat at six auxiliary weights, two loss-component ablations, and multi-token prediction (MTP) across three matched seeds. Full NextLat reduces final-layer effective rank from 205.28 to 123.88 and brings same-state histories closer in cosine distance. Its three-turn discrimination accuracy falls from 86.81% to 84.85%, and it assigns more probability to illegal turns on all five route cohorts. At 0.05×, effective rank falls to 198.95 with small observed route-level changes. Reusing saved checkpoints, we audit the layer choice in the rank calculation, explain why the original sampled sequence-compression score has limited resolution here, and test how hidden-state geometry relates to the predictive distribution.

## 1. Research question

Two taxis can reach the same intersection with the same destination through different paths. A compact navigation model could represent those histories similarly and still distinguish locations where a future turn is legal in one history and illegal in another. We ask how strongly the NextLat objective encourages that compression and what happens to predictions as its weight increases. This distinguishes three measurements: how many effective dimensions the model uses, how close two representations are, and how similarly the model predicts or navigates afterward.

## 2. Experimental setup

We train on 1,000,000 published Manhattan random-walk routes, packed into 256-token blocks. Evaluation uses a separate shard. The architecture is an autoregressive Transformer with eight layers, eight heads, and width 384. Matched runs share initialization seed, data order, and budget of 5,645 steps at batch size 32. NextLat and MTP use a prediction horizon of eight. Full NextLat combines NTP with Smooth L1 on its predicted hidden state and KL divergence on its predicted token distribution, weighted at 1.0 and 0.1. We scale both weights together or isolate one component. The latent predictor is a three-layer MLP with hidden width 1,536.

| Setup | This study | Teoh et al. [1] |
| --- | --- | --- |
| Backbone | 8 layers, width 384, 8 heads | 48 layers, width 384, 8 heads |
| Random-walk data | 1 million routes | 91 million routes |
| Training | 5,645 steps, batch 32 | 400,000 steps, batch 256 |
| Full NextLat | Horizon 8, weights 1.0 and 0.1 | Horizon 8, weights 1.0 and 0.1 |

All 30 objective–seed runs and their three saved CPU evaluation milestones are present in the evidence archive. The original paper is the source of its published model scores. We use our own saved checkpoints for all new diagnostics.

<!-- pagebreak -->

## 3. Objective sweep and route transfer

Effective rank is the exponentiated entropy of the normalized singular values of the final activations. Three-turn discrimination tests pairs of different intersections where three specified turns are legal from both histories. The model must assign higher probability to a decisive fourth turn in the history where that turn is legal.

| Objective | Effective rank | Ordinary illegal-turn mass (%) | Three-turn discrimination (%) |
| --- | ---: | ---: | ---: |
| NTP | 205.28 | 10.59 | 86.81 |
| NextLat 0.05× | 198.95 | 10.45 | 86.72 |
| NextLat 0.10× | 191.01 | 10.46 | 86.72 |
| NextLat 0.25× | 173.92 | 10.65 | 85.94 |
| NextLat 0.50× | 149.17 | 11.05 | 84.85 |
| Full NextLat | 123.88 | 11.77 | 84.85 |
| NextLat 2.00× | 108.46 | 12.96 | 83.68 |
| Smooth L1 only | 127.23 | 11.34 | 84.38 |
| KL only | 215.41 | 10.70 | 87.02 |
| MTP | 198.24 | 10.77 | 85.72 |

Smooth L1 alone reproduced most of the rank decrease. The full objective’s three-turn difference was −1.95 percentage points (pp), with a paired route-bootstrap 95% interval of [−3.43, −0.52] and a paired seed SD of 0.78 pp. The 0.05× condition had no clear change in CPU illegal-turn mass or destination reach across any of the five cohorts. At 0.10×, the GPU illegal-turn gap rose by 0.27–0.52 pp across cohorts despite lower illegal-turn mass on the ordinary held-out test. We find no consistent navigation improvement from the low-weight sweep.

![CPU route transfer by objective and cohort. Dots show matched three-seed means against NTP. Intervals resample held-out routes with the seeds fixed.](figures/route-transfer-cpu-paired.png)

<!-- pagebreak -->

## 4. Calibration, navigation, and layerwise rank

The five route cohorts are held-out random walks, shortest hops, perturbed hops, and the published shortest and noisy route sets. Each cohort has 1,000 fixed prefixes. Illegal-turn mass conditions on turn tokens. Native top-1 legality uses the full vocabulary. For greedy rollouts, we distinguish any valid arrival at the destination from strict success, which requires EOS at the destination within a shared 100-token budget.

One scalar temperature per checkpoint was fit on 1,000 separate random-walk prefixes. On the untouched CPU cohorts, scaling narrowed the full NextLat illegal-turn gap from 1.01–1.38 pp to 0.51–1.01 pp. Greedy oracle masking supplied legal turns and allowed EOS at the destination. On random-walk prefixes it raised arrival from 12.1% to 30.2% for NTP and from 10.4% to 26.4% for full NextLat. Both models benefited, and full NextLat still reached fewer destinations on this cohort. This check leaves open differences in ranking legal actions and stopping.

### Rank audit

We captured token embeddings, all eight raw block outputs, and the final normalized activation on the same 256 × 256 packed held-out tokens for each of six checkpoint evaluations. We computed uncentered SVDs in CPU FP32, discarded singular values below 10⁻¹², and applied the same entropy formula at every layer. We verified tensor equality between the hooks and the corresponding model outputs. This isolates the extraction choice from the environment, samples, and rank estimator.

{{RANK_RESULT}}

![Layerwise rank and the controlled extraction comparison. Faint lines show individual training seeds, and solid lines show their means.](figures/rank-audit.png)

The released NextLat evaluator selects the first value returned by the model, which the pinned implementation returns as token embeddings. The paper describes the final-layer state [1, 3]. The audit tests both selections on our checkpoints. Which implementation produced the authors’ published results remains unverified.

<!-- pagebreak -->

## 5. Why the sequence-compression score is near its floor

Sequence compression asks whether continuations generated after one history are still supported after a different history that reaches the same intersection and aims for the same destination [1, 2]. We retain the original replication endpoint for this project. Generate 30 suffixes from the first history at temperature 1 with full-vocabulary sampling, score them under the second history, and count a pair as passing only if every sampled suffix has every token above probability 0.01. We score through EOS or the total 100-token cap. The saved evaluation covers the same 100 equivalent-state pairs for each seed.

| Suffixes required to pass | NTP (%) | Full NextLat (%) |
| ---: | ---: | ---: |
| 1 | 67.43 | 64.31 |
| 5 | 20.31 | 16.63 |
| 10 | 6.37 | 4.68 |
| 20 | 1.18 | 0.80 |
| 30 | 0.33 | 0.33 |

For K below 30 we compute the exact fraction of equally likely size-K subsets that would pass, using the original 30 samples per pair. This uses the observed dependence between suffixes from the same pair. We keep the same generated tokens for the prespecified per-token thresholds 0.001, 0.003, 0.01, 0.03, and 0.1. On all 300 pair–seed observations the original score is 0.33% for each arm. The steep fall with K shows why a near-zero pair pass rate can coexist with substantial individual suffix acceptance.

To control length we match within seed and route pair on generated suffix length bin and whether EOS was sampled. Mean suffix lengths were 39.96 versus 42.06 before balancing and 40.75 versus 41.00 afterward. The balanced individual acceptance difference was −2.57 pp [−4.39, −0.74]. Balancing left too few suffixes to estimate all-30 in any pair. As a separate check, requiring every token through a fixed horizon of 5, 10, 20, or 30 to pass gave small differences whose route-bootstrap intervals all included zero. Threshold and length diagnostics describe sensitivity of the score, while the original all-30 result remains the replication endpoint.

![Suffix acceptance under a common archived sampling setup. The dashed lines in A use a matched length-bin and EOS sample. B varies the probability cutoff on the original individual suffixes. C fixes the scored horizon at the 0.01 threshold.](figures/suffix-acceptance.png)

<!-- pagebreak -->

## 6. Do smaller distances imply more similar predictions?

Cosine distance measures the angle between two final hidden vectors. Jensen–Shannon divergence (JS, in nats) compares their full next-token distributions. On the original 100 matched histories, each pair shares current intersection, destination, prefix length and last direction token. Full NextLat’s mean cosine distance fell from 0.1104 to 0.0568, while JS moved from 0.0409 to 0.0445. The paired 95% intervals were [−0.0600, −0.0476] for cosine and [−0.0007, 0.0081] for JS. The mean unadjusted within-model Spearman correlations were 0.541 (NTP) and 0.610 (NextLat). The correlation between the two paired changes was 0.229.

The original pairs contain 95 distinct destinations, leaving one residual degree of freedom for the full adjustment. For that adjustment we use a second, graph-selected panel of 150 pairs, six per destination, from the same held-out shard. This panel controls destination through fixed effects and includes incoming direction token, whether the histories used the same incoming edge, and prefix length. We residualize both ranked outcomes and recompute the correlations in 4,000 route-pair bootstrap draws stratified by destination. Checkpoint pairs and seeds stay aligned in each draw.

{{GEOMETRY_RESULT}}

![Paired changes and cosine–JS associations on the repeated-destination panel. Small dots are training seeds. The larger points and intervals summarize matched route-pair resamples.](figures/geometry-behavior-matched.png)

## 7. Conclusion and limitations

At this training scale, NextLat compresses the representation and changes what the model predicts. Low-weight NextLat can reduce rank with little observed change in behavior, while stronger supervision increases the probability assigned to illegal turns and lowers discrimination in the three-turn stress test. The layer audit and low-resolution continuation endpoint constrain what can be claimed across studies. Geometry and behavior are related across pairs, but the analyses provide no causal estimate of how changing a hidden-state distance would change navigation. Route intervals condition on the saved weights. Three seeds give limited information about variability across future training runs.

## References

[1] Teoh et al. Next-Latent Prediction Transformers Learn Compact World Models. arXiv:2511.05963, Table 1 and Appendix F.1.

[2] Vafa et al. Evaluating the World Model Implicit in a Generative Model. NeurIPS, 2024.

[3] Teoh et al. NextLat public implementation, commit 3770be6009cea2b3c455a9ce7f2ca88b504bb955.
