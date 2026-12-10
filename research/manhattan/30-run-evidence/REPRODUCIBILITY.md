# Final Manhattan evaluation

The evidence bundle contains individual training-seed results, comparisons against the NTP checkpoint with the same seed, frozen evaluation inputs, and plotting code. Use the coverage table to identify partial cells before quoting averages.

## Training setup and comparison with NextLat

| Item | This Manhattan study | Teoh et al., Manhattan |
| --- | --- | --- |
| Decoder | 8 layers, width 384, 8 heads | 48 layers, width 384, 8 heads, about 89 million parameters |
| Training data | 1,000,000 random-walk routes from eight shards, packed into 180,669 blocks of 256 tokens | 91 million random-walk sequences, about 4.7 billion tokens, with sequence packing |
| Training budget | 5,645 AdamW steps, batch 32, microbatch 4, 46,243,840 token slots in 180,640 blocks | 400,000 steps over six epochs, batch 256 |
| Optimization | AdamW, learning rate 0.0001, weight decay 0.01, betas 0.9 and 0.95, gradient clipping at 1.0 in the local runner | Table 3 lists the same learning rate, weight decay, and betas. The released Manhattan sweep config sets gradient clipping to null. |
| Auxiliary horizon | 8 for NextLat and MTP. NTP has no auxiliary horizon. | 8 for NextLat, MTP, and JTP |
| Latent dynamics | 3 linear layers, hidden width 1,536, GELU and a residual connection | 3-layer MLP, hidden width 1,536 |
| Full NextLat coefficients | Smooth L1 1.0, KL 0.1, auxiliary CE 0 | Smooth L1 1.0, KL 0.1 in Table 3 |
| Training seeds and hardware | 1234, 1235, 1236 on A100 | H100 NVL |
| Held-out rank | 256 held-out blocks of 256 tokens. Final normalized representation for NTP and NextLat, first prediction-head normalized features for MTP. Retain singular values at or above 1e−12. | Appendix D.1 uses the same block dimensions and cutoff, final layer for GPT and NextLat and the next-token prediction head for MTP. |
| Navigation evaluation | Five frozen cohorts with eight observed turns and up to 100 generated tokens | §4.1 and Appendix D.1 evaluate a different pickup–dropoff and rollout protocol. The absolute navigation percentages are protocol-specific. |

A training epoch in this study is a shuffled pass over the fixed packed subset, dropping the final 29 blocks. Counts of token slots include headers and EOS. The main tokenizer has 4,587 entries and EOS is token 1. Shard 362 supplied held-out random walks. Model and loss definitions use upstream commit `3770be6009cea2b3c455a9ce7f2ca88b504bb955`.

[Paper §4.1](https://arxiv.org/html/2511.05963v1#S4.SS1) · [Appendix D and Table 3](https://arxiv.org/html/2511.05963v1#A4) · [Released Manhattan sweep configuration](https://github.com/JaydenTeoh/NextLat/blob/3770be6009cea2b3c455a9ce7f2ca88b504bb955/config/manhattan/nextlat_manhattan.yaml)

| Condition | Smooth L1 coefficient | KL coefficient |
| --- | ---: | ---: |
| NTP | 0 | 0 |
| NextLat 0.05× | 0.05 | 0.005 |
| NextLat 0.10× | 0.10 | 0.010 |
| NextLat 0.25× | 0.25 | 0.025 |
| NextLat 0.50× | 0.50 | 0.05 |
| Full NextLat | 1.0 | 0.1 |
| NextLat 2.00× | 2.0 | 0.2 |
| Smooth L1 only | 1.0 | 0 |
| KL only | 0 | 0.1 |
| MTP | 0 | 0 |

MTP uses separate future-token heads. Its auxiliary term is the mean CE for the future heads with weight 1.0. It shares depth, head count, hidden width, data and seed with the other runs. The local checkpoints contain 17,685,120 parameters for NTP, 21,814,656 for each NextLat variant, and 31,850,112 for MTP. The auxiliary parameters are counted even when one NextLat loss coefficient is zero.

## P0 · Objective sweep and route policy

- Frozen route digest `d105fe7de4876dd8400058927ad5de084043c6eec9dbaecee12ce8b481d004c5`. Its JSON records each case and the original published-file and training-array digests. The matched random walk, shortest-hop and perturbed-hop cohorts share 1,000 origin–destination pairs absent from the packed training pairs. Each of the two published cohorts has its own 1,000 cases. Match across models within each cohort. Match across policies within the three controlled cohorts only.
- Illegal-turn probability is the sum of probabilities of graph-invalid turn tokens after renormalizing over turn tokens. Top-1 legality uses the highest-probability token over the complete vocabulary. The ordinary objective top-1 score includes valid EOS predictions at the destination. The route-cohort top-1 score uses nonterminal prefix positions.
- Three-turn discrimination compares the decisive fourth-turn probability after three shared legal turns, using 384 matched history pairs and both directions per pair. Ties receive half credit. The two directions stay together during pair resampling.
- Detect missing checkpoints or summaries through `tables/coverage.csv`. The CPU FP32 replay estimates teacher-forced legality and calibration for the same route IDs and has its own table family. The original greedy rollouts use GPU BF16 mixed precision. The CPU FP32 fallback is a complete greedy replay with the same cases, budgets and graph, reported in its own route family. It caches K/V from the pinned attention projections and runs an outcome-parity check against uncached decoding on eight routes per cohort and checkpoint, for both native and oracle modes when applicable. Archived low-weight summaries can appear before their per-route replays and have seed-standard-deviation entries where enough seeds are present.

## P1 · Calibration and checkpoints

- A separate sample of 1,000 random-walk prefixes comes from the first 100,000 rows of the held-out random-walk shard, with origin–destination pairs disjoint from all five test cohorts. Each prefix contains eight observed turns. The evaluator verifies the input digests and saves the calibration case IDs. One positive temperature per checkpoint minimizes full-vocabulary negative log-likelihood on this split. The frozen test cohorts are used only for evaluation.
- Report raw and calibrated full-vocabulary and turn-conditional entropy, illegal-turn mass, NLL, Brier score and 15-bin top-label ECE against the recorded next token. A recorded turn is one legal continuation, so these calibration metrics measure agreement with the route source's token distribution. Positive scalar temperature leaves within-prefix order unchanged. Changes in illegal mass after scaling can assess sensitivity to calibration. They cannot identify the training-time cause by themselves.
- Recorded milestones are 564, 2,822, and 5,645 steps. The evaluator loads saved checkpoints only. Report CPU FP32 and GPU BF16 replay results separately. At each available milestone it runs the same rank and ordinary legality sets, scores the matched three-turn cases, and computes the upstream objective on the first 32 fixed rank blocks without gradient updates. Loss columns report raw components, with `mse_loss` denoting Smooth L1 in the pinned implementation and `mtp_loss` denoting the weighted future-head CE contribution. Empty entries indicate an unavailable or inapplicable measurement.

## P2 · EOS, oracle mask and compression

- Greedy rollouts get 100 new tokens after the fixed prefix. A generated EOS consumes one token. A strict success requires EOS at the destination. A premature EOS, non-turn or graph-illegal turn terminates a native rollout. Destination reached credits any valid arrival before termination, even without EOS. Remaining budget, prefix length, graph traces and EOS vocabulary handling are checked before inference.
- The oracle rollout masks every token except graph-valid outgoing turns and permits EOS only at the goal. It uses the same prefix, model weights, greedy choice and budget. A reachable-goal check or a shortest-path policy is not supplied. A dead end without an allowed action is recorded separately. Oracle outcomes quantify planning with supplied local legality.
- Matched-state geometry uses the final position of two distinct histories that share prefix length, destination and last token. Cosine distance describes the final features. Jensen–Shannon divergence describes the next-token distributions in nats over the whole vocabulary. The strict sequence test samples 30 continuations from one history and checks that all sampled tokens through EOS or the local 100-token sequence cap have probability greater than 0.01 under the other history. It is a separate behavioral measurement and sensitive to this threshold and sampling protocol.

## Uncertainty and files

- `individual-seeds.csv` lists raw seed means and paired differences. `matched-comparisons.csv` includes the sample SD of seed means and the sample SD of paired seed differences. With a single seed, the seed SD is empty.
- Fixed-seed 95% percentile intervals use 10,000 paired resamples of route or history-pair IDs with RNG seed 721. A resample uses the same case IDs for the condition, matched NTP and all available training seeds. These intervals are conditional on the trained checkpoints. Published cohorts are resampled independently across cohorts. Test ECE, effective rank and metrics available only as stored means have seed variation in the current tables. The reported comparisons are descriptive across outcomes.
- Vector figures are supplied as PDF and SVG alongside 300 dpi PNG copies. In the objective figure each colored point is a seed and each black tick is an available-seed mean. In paired route figures bars show fixed-seed paired bootstrap intervals where all displayed seeds have case records. Geometry bars show one training-seed standard deviation on either side of the mean. Destination reached and destination + EOS have separate panels.

From the evaluation workspace with the pinned upstream checkout and dependencies installed, regenerate local figures and tables with

```bash
python -m manhattan.final_report --raw /path/to/manhattan-final/raw --out /path/to/manhattan-final
```

For a frozen model, run the relevant evaluator phase against the original NYU run root

```bash
python -m manhattan.final_evaluation --root /path/to/nextlat-manhattan-v1 \
  --condition full --seed 1234 --phase routes
python -m manhattan.final_evaluation --root /path/to/nextlat-manhattan-v1 \
  --condition full --seed 1234 --phase diagnostics
python -m manhattan.final_evaluation --root /path/to/nextlat-manhattan-v1 \
  --condition full --seed 1234 --phase curves
```

`scripts/manhattan_final_eval.sbatch` runs the GPU phases. `scripts/manhattan_final_cpu_screen.sbatch` runs the FP32 teacher-forced fallback. `scripts/manhattan_final_collect.sbatch` packages raw evidence and rebuilds tables and figures on NYU.
