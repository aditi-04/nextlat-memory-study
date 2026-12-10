#!/usr/bin/env bash
#SBATCH --job-name=nextlat-final-screen
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=00:25:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Manhattan workspace}"
run_dir="${SCRATCH:?Run on NYU Burst}/nextlat-manhattan-v1"
conditions=(gpt full half-weight double-weight smooth-l1 kl mtp weight-005 weight-010 weight-025)
index=${SLURM_ARRAY_TASK_ID:?Use an array index}
phase=${1:-screen}
[[ "$phase" == screen || "$phase" == curves-cpu || "$phase" == navigation-cpu ]]
image=${MANHATTAN_IMAGE:-/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif}
overlay=${MANHATTAN_OVERLAY:-$SCRATCH/nextlat-containers/nextlat.ext3}
export PYTHONPATH="$run_dir/deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR="$run_dir/matplotlib"
singularity exec --overlay "$overlay:ro" "$image" /ext3/nextlat/venv/bin/python \
    -m manhattan.final_evaluation --root "$run_dir" --condition "${conditions[index / 3]}" \
    --seed "$((1234 + index % 3))" --phase "$phase" --device cpu --threads "$SLURM_CPUS_PER_TASK"
