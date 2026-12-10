# Partial GPU results: matched response-supervised models

**Four matched seeds (1240–1243), 6,000 updates, dense training delays 4–16; evaluated at delay 64. NextLat uses lambda=1.** These are newly retrieved GPU metrics, separate from the earlier three-seed CPU study. This is not the completed five-seed study.

| Metric | NTP | NextLat |
|---|---:|---:|
| Native answer accuracy | 69.2% +/- 13.7% | 64.6% +/- 2.4% |
| Before-query logistic bit probe | 62.6% +/- 2.5% | 67.4% +/- 12.2% |
| Non-answer outputs | 1.1% +/- 2.2% | 0.0% +/- 0.0% |
| Pass training gate | 3/4 | 3/4 |

Values are mean +/- sample SD across training seeds.

## Interpretation

The earlier large CPU advantage has not repeated in this four-pair GPU subset. Native accuracy averages 69.2% for NTP versus 64.6% for NextLat; cue decoding averages 62.6% versus 67.4%. Both comparisons vary across seeds, and these data do not establish a reliable superiority or harmful compression. Non-answer generation is rare in these response-supervised models.

NTP seed 1243 fails the training gate; NextLat seed 1241 fails it. Therefore incomplete learning remains a confound. Retain these models and report the failures. NTP seed 1242 has especially high long-delay native accuracy; the mean difference should not be treated as a consistent seed-wise advantage.

The new cue metric is the existing logistic probe, not an affine/CE-probe replication. Normal native prediction retains full causal attention. Failed probing does not prove information erasure.

## Per-seed delay-64 results

| Seed | NTP native | NextLat native | NTP bit probe | NextLat bit probe | NTP / NextLat training gate |
|---:|---:|---:|---:|---:|---|
| 1240 | 66.8% | 66.4% | 64.8% | 59.9% | pass / pass |
| 1241 | 60.5% | 61.3% | 63.9% | 56.0% | pass / fail |
| 1242 | 89.2% | 66.4% | 62.6% | 83.3% | pass / pass |
| 1243 | 60.2% | 64.5% | 59.1% | 70.4% | fail / pass |

All 17 evaluated delays are retained in per_seed.csv and aggregate.json. Raw exports, SHA-256 checksums and the scope/limitations are retained in audit.json.

Next: finish seed 1244, aggregate every planned lambda/supervision cell, and examine the learning gates and frozen-head refits before making a final interpretation.
