# NYU Cloud Bursting launch

Prepared for Aditi and Sushanth. CPU environment validation and the A100 execution
check passed. Full training jobs are queued; see [STATUS.md](STATUS.md). These
instructions also document how to reproduce setup on a fresh account.

Source guides: [Compute Resource](https://docs.google.com/document/d/1rUnUVEu7RACqqDupS5cuu8z9OS4sJS0onwlb4D3GtnE/edit)
and [Cloud Bursting Access and Job Guide](https://drive.google.com/file/d/1nf8u4gsuh40yC43hU7JhsxagmWRY6qm_/view).
Their Assignment 1 model and results are not used in this project; only the
documented course infrastructure workflow is adapted here.

1. Connect to NYU VPN off campus; open https://ood.burst.hpc.nyu.edu/ in Safari
   and complete NYU SSO/MFA.
2. Start one CPU JupyterLab session: 0 GPUs, account
   `csci_ga_3033-134-2026fa`, partition `n2c48m24`, 1 hour,
   optional options `--cpus-per-task=4 --mem=16G`. Wait for Running, then Connect.
3. Upload `nextlat-cluster-source.zip` through JupyterLab. Extract into your
   chosen project directory. The archive includes pinned upstream source and
   its Git metadata; no local environment, datasets, or checkpoints are included.
4. From the extracted `nextlat-published` root, run `bash cluster/setup.sh`.
   This creates a dedicated overlay in `$SCRATCH/nextlat-containers`, installs
   Python 3.12 and CUDA PyTorch 2.6.0, runs the eight validation tests, and
   generates the full fixed synthetic corpus on the CPU node. Existing course
   overlays are not modified. Shared image/template paths are from the guide;
   the setup stops if either is unavailable.
5. Run `bash cluster/submit.sh smoke`. Record the ID. Check `squeue --me`,
   `sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed`, and `logs/`.
   Both algorithms must complete their paper-width 10-step checks, the log must
   contain `NEXTLAT_GPU_SMOKE_OK`, and Slurm must report COMPLETED with 0:0.
6. Inspect smoke runtime and memory before full training. Then submit
   `bash cluster/submit.sh gpt`. After it completes, submit
   `bash cluster/submit.sh nextlat`. Each reserves one A100 for at most 10 hours;
   these are limits, not measured runtime estimates. If a run reaches its limit,
   inspect its logs and checkpoint before explicitly archiving the matching
   `logs/submitted-*.jobid` record and resubmitting. Training resumes automatically.
7. Verify both final `results.json` files, steps=20000, and COMPLETED/0:0 in
   Slurm. Download logs, results, and the final checkpoints needed for analysis.
   End the CPU interactive session when it is no longer needed. Independent
   batch jobs survive closure of that session; do not submit duplicates.

If the GPU queue is long, `bash cluster/submit_chain.sh` may be used after the
smoke job is submitted, instead of the two manual full-run submissions. Slurm
holds GPT until the smoke job exits successfully, then holds NextLat until GPT
exits successfully. An invalid dependency cancels the dependent job. The full
jobs also verify the smoke output and finite losses/gradients, and screen the
observed step time against their ten-hour limit before starting training. The
runtime estimate is approximate; inspect the logs and checkpoint if it is rejected.

The launcher starts only seed 1234. Additional seeds and memory-task experiments
follow after this comparison is evaluated. A smoke pass validates execution,
not the paper's accuracy claim. No additional GPU workload is used to avoid the
course's idle shutdown policy.
