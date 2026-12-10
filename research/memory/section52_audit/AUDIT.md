# Audit of Section 5.2 in Midterm_Report_SDL.pdf

The original PDF is unchanged. This audit checks the 24-model CPU study with seeds 1237,1238,1239, final-normalized before-query states and delay 64. It does not substitute newer GPU results.

## Verified replacement table

| Condition | Native recall (%) | Affine OLS (%) | CE probe (%) | Training gate |
|---|---|---|---|---|
| Dense / full / NTP | 18.2 +/- 19.7 | 50.9 +/- 0.9 | 51.3 +/- 0.1 | 2/3 |
| Dense / full / NextLat | 40.6 +/- 14.2 | 53.6 +/- 7.9 | 59.1 +/- 5.5 | 2/3 |
| Dense / response / NTP | 60.3 +/- 12.8 | 56.3 +/- 4.0 | 57.0 +/- 6.0 | 3/3 |
| Dense / response / NextLat | 79.9 +/- 4.5 | 83.4 +/- 11.3 | 82.7 +/- 7.1 | 3/3 |
| Sparse / full / NTP | 22.3 +/- 20.9 | 51.0 +/- 2.7 | 52.3 +/- 1.0 | 3/3 |
| Sparse / full / NextLat | 9.2 +/- 8.1 | 50.2 +/- 2.1 | 61.6 +/- 4.8 | 3/3 |
| Sparse / response / NTP | 61.6 +/- 9.4 | 58.5 +/- 2.3 | 63.7 +/- 1.8 | 3/3 |
| Sparse / response / NextLat | 77.7 +/- 8.9 | 80.6 +/- 16.2 | 82.4 +/- 12.6 | 3/3 |

Mean +/- sample SD across the three training seeds. All native-recall values and learning gates in the supplied Section 5.2 match this archive. Every affine-OLS cell differs in its mean, SD, or both. Sparse/response/NTP CE should be 63.7 +/- 1.8, rather than 63.6 +/- 1.7.

## Other affected locations

Section 5.1 repeats the two mismatched dense/response OLS values: replace 58.3 +/- 9.6 and 84.7 +/- 12.6 with 56.3 +/- 4.0 and 83.4 +/- 11.3. NTP ridge SD rounds to 6.0, not 5.9, from 5.9505 percentage points.

Figure 1 should be replaced from the verified archive, not only its caption edited. For example, its final-delay OLS values repeat the mismatched table; panel D also depicts nuisance decoding around 50% for NextLat, whereas the archived final-normalized affine probe at delay 16 is 25.8 +/- 0.5% (NTP: 68.1 +/- 27.4%).

## Why the recent GPU numbers differ

The PDF describes CPU seeds 1237–1239. The newly retrieved partial GPU comparison uses matched seeds 1240–1243, response supervision, lambda=1 and CUDA training. Its before-query cue metric uses the earlier logistic-regression probe, not this OLS/ridge/official-CE suite. Native GPU recall of 69.2 +/- 13.7% (NTP) versus 64.6 +/- 2.4% (NextLat) is a separate experiment; it should be added as a clearly labeled follow-up rather than replacing the CPU table. The existing CPU advantage has not repeated in that four-pair GPU subset.

## Verification

Recomputed every Section 5.2 native, OLS and CE mean and sample SD from the 24 individual probe records, checked against all_results.json and aggregate.json, and confirmed the original workspace, repository and archived supplement have the same aggregate. The included evidence verification passes 457 file hashes and 704 probe aggregates. The origin of the supplied PDF's different OLS numbers could not be established from these archived artifacts.

## Sources

/Users/sushanth.c/Documents/Codex/nextlat-memory-study/results/probes_midterm/aggregate.json
/Users/sushanth.c/Documents/Codex/nextlat-memory-study/results/probes_midterm/all_results.json
/Users/sushanth.c/Documents/Codex/nextlat-memory-study/results/probes_midterm/protocol.json
/Users/sushanth.c/Documents/Codex/nextlat-memory-study/results/probes_midterm/probe_results.png


## Independent training-gate recheck

All 24 individual gate flags were recomputed from native held-out recall at every configured training delay, using the original plan threshold of >=95%. Dense schedules check all integers 4–16; sparse schedules check 4,8,16. Delay 64 is outside this gate. Every recomputed flag agrees with the saved probe record.

The PDF counts are correct as individual-model counts: dense/full NTP 2/3, dense/full NextLat 2/3, and all six other conditions 3/3. But the dense/full passing sets differ:

| Seed | NTP minimum short-delay recall | NextLat minimum short-delay recall | Both pass? |
|---:|---:|---:|---|
| 1237 | 100.00% | 91.41% | No |
| 1238 | 88.09% | 98.05% | No |
| 1239 | 100.00% | 95.70% | Yes |

NTP seed 1238 fails at delay 16. NextLat seed 1237 fails at delays 4 and 9. Thus the matched dense/full comparison passes for only seed 1239: 1/3 pairs. Every other schedule/supervision pair passes for all 3/3 seeds.

Recommended column label: Individual-model learning gate (passed seeds/3). Add: For dense/full, only one matched NTP–NextLat pair passes the gate for both objectives; comparisons remain confounded by incomplete learning.
