# Cluster training results

**Aditi & Sushanth — Science of Deep Learning**  
**Verified: November 12, 2026 (America/New_York)**

NYU VPN is connected and Open OnDemand is accessible. Both full training runs
finished. The dashboard shows no active jobs. Final metrics, training histories,
validation histories, model configurations, environments and logs were downloaded.
Checkpoints remain on the cluster.

| Run | Job | Steps | Official sampled full-path accuracy | Greedy full-path accuracy |
|---|---:|---:|---:|---:|
| GPT / NTP | 29574 | 20,000 | 18.625% | 18.965% |
| NextLat | 29575 | 20,000 | 98.630% | 99.500% |

Each model was evaluated on 20,000 held-out Path-Star G(5,5) examples. These are
one matched seed (1234), not averages across seeds. Both result files report
`status: completed`, both logs end with the job success marker, and both training
histories contain 20,000 rows ending at step 20,000. The error logs contain only
the bf16/Tensor Core precision advisory. Slurm accounting exit codes were not
independently queried during this browser-only check.

The runs used the official generator, GPT/NextLat implementations and sampled
path evaluator at upstream commit `3770be6009cea2b3c455a9ce7f2ca88b504bb955`,
through our single-GPU runner with matched trunk initialization, gradient
accumulation and a separate validation set. Configuration: 200,000 training graphs,
12 layers, width 384, 6 heads, effective batch 512, 20,000 steps, bf16 and one A100.
This validates the expected qualitative separation on the published synthetic
task; it is not a full multi-seed replication of every paper result.

## Saved evidence

- `full_runs_seed1234/gpt/`: NTP metrics, histories, configuration and logs.
- `full_runs_seed1234/nextlat/`: NextLat metrics, histories, configuration and logs.
- `full_runs_seed1234/comparison.json`: machine-readable comparison.
- `full_runs_seed1234/RESULTS.md`: interpretation and next steps.
- `validation_29555/`: earlier A100 execution check (COMPLETED, exit 0:0).

## Remote locations

Project: `/home/sc12712/coursework/nextlat/nextlat-published`.
Final runs: `runs/gpt_paper_seed1234/` and `runs/nextlat_paper_seed1234/`.
Logs: `logs/nextlat-gpt-29574.{out,err}` and
`logs/nextlat-nextlat-29575.{out,err}`.
Overlay: `/scratch/sc12712/nextlat-containers/nextlat.ext3`.
Course account: `csci_ga_3033-134-2026fa`.
The earlier allocated CPU session was explicitly released.

## Next project work

The separate memory extension already has three paired CPU pilot seeds; these
Path-Star GPU results are baseline validation. Next, run controlled auxiliary-loss
weight and predictor-width sweeps on the memory task, with longer retention delays,
full-attention recall, single-state probes and attention-free latent rollouts.
No new jobs were submitted in this check. If scheduler accounting is needed,
query `sacct -j 29574,29575 --format=JobID,JobName,State,ExitCode,Elapsed`
from an allocated course CPU session.
