# Manhattan final diagnostics

The frozen analysis reuses the six final NTP and full NextLat checkpoints from the complete 30-run sweep. All inference is read-only. The verified training milestones are 564, 2,822, and 5,645 steps. The earlier evidence folder in the archive retains separate CPU and GPU coverage records.

## Effective rank

- The same 256 held-out packed blocks, each 256 tokens, are rebuilt via the study’s original `rank_blocks` function. Every rank record includes their common SHA-256 digest, the checkpoint file digest, its inference dtype, and the upstream commit.
- CPU FP32 activations include the token embedding lookup, raw outputs of blocks 1–8 and the final normalized hidden state. A forward hook captures each tensor. Equality checks confirm which hidden-state return corresponds to the embedding lookup and which corresponds to the final norm.
- Compute an SVD of the uncentered activation matrix in each case. The controlled comparison discards singular values below 1e-12, normalizes by their sum, and exponentiates their entropy. Each record also stores the spectrum and the result with a floor applied after normalization, as in the released script. This leaves the main comparison controlled for the estimator. The audit tests the released tensor selection on our input and weights. It cannot establish which implementation generated the authors’ Table 1.

## Suffix acceptance

- Primary replication result uses the originally archived 100 pairs × 3 seeds, 30 full-vocabulary ancestral suffix draws per model and pair, temperature 1, RNG seed 9182 and 100 total tokens including the prefix. Score in one direction, through EOS or the cap. The pass criterion requires every generated token to have probability strictly greater than 0.01 under the alternative prefix. We verify exactly that the endpoint matches all six original records.
- The fixed threshold grid in `source/diagnostic_protocol.json` is 0.001, 0.003, 0.01, 0.03, and 0.1. Re-use the same suffixes for every threshold. For a pair with (m) passing among (n) sampled suffixes, all-K is `comb(m,K)/comb(n,K)`, the exact share of subsets without replacement. K=1 is individual acceptance. K=30 on the unfiltered set is the original all-30 result. An interval of zero width at a floor reflects the observed resample distribution.
- Length control uses equal counts in predeclared token bins 1–10, 11–25, 26–50 and 51–100, crossed with EOS versus cap, inside each seed and pair. Selection uses a fixed RNG independent of probability. Balanced estimates require at least K matched suffixes in both arms. The fixed-horizon sensitivity scores the first 5, 10, 20, or 30 tokens conditional on the archived suffix reaching that horizon, using the original recorded first failure. This check is evaluated only at 0.01. The report also provides raw per-suffix outcomes and length-stratified estimates.

## Geometry and behavior

- JSD is in nats using the full next-token softmax. Cosine distance uses final-layer states. The original 100 pairs share current intersection, destination, prefix length and incoming token. We replay a second, outcome-blind panel from the same held-out shard with six disjoint-source pairs for each of 25 destinations. Original equivalent-state prefixes are excluded. For every pair the graph audit traces each prefix, confirms the same current intersection, and records whether the incoming edge also matches. Incoming direction token and physical edge can differ as controls.
- Report Spearman correlations within arm and on paired NextLat-minus-NTP changes. The adjusted statistic is Pearson correlation of rank residuals after destination fixed effects, incoming-token indicators, same-incoming-edge status, and ranked prefix length. The original panel has insufficient residual degrees of freedom for adjusted estimation. New panel fits are repeated in every bootstrap sample. Bootstrap resamples 4,000 matched route-pair draws, within destination for the repeated panel. Training seeds are held fixed and shown individually. The paired `seed_sd` fields describe separate seed variability.

## Reproduction

The sample protocol is stored in `source/diagnostic_protocol.json`. The source tabulation and plotting scripts are in the same directory. The NYU Slurm receipts for the effective-rank and repeated-pair evaluations were 70471 and 70472. Those jobs load final saved model weights and use the pinned container, package dependencies, and explicit scratch mount. The first rank launch stopped at the dependency import before running inference. The retried build used the verified scratch bind so the existing PyArrow installation was available.

Run the local analyses against the original evidence folder in this archive. `--raw` for the behavioral diagnostic script points at `manhattan-final/raw`, and the normalized graph input is `final-diagnostics/raw/encoded_graph.json`. The repeated-pair comparison reads its six scored JSON files and route design from `final-diagnostics/raw`. Use `source/plot_freeze.py final-diagnostics` to regenerate the three diagnostic figures as PDF, SVG, and PNG. The formal report has the matching Markdown source and a ReportLab renderer.

- [NextLat, Table 1 and Appendix F.1](https://arxiv.org/html/2511.05963v7)
- [Vafa et al., NeurIPS 2024](https://papers.nips.cc/paper_files/paper/2024/hash/2f6a6317bada76b26a4f61bb70a7db59-Abstract-Conference.html)
- [Released rank evaluator](https://github.com/JaydenTeoh/NextLat/blob/3770be6009cea2b3c455a9ce7f2ca88b504bb955/data/manhattan/latent_compression.py)
