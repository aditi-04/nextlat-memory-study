#!/usr/bin/env bash
#SBATCH --job-name=nextlat-final-eval
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:20:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Manhattan workspace}"
run_dir="${SCRATCH:?Run on NYU Burst}/nextlat-manhattan-v1"
phase=${1:?Pass routes, diagnostics or curves}
conditions=(gpt full half-weight double-weight smooth-l1 kl mtp weight-005 weight-010 weight-025)
index=${SLURM_ARRAY_TASK_ID:?Use an array index}
if [[ "$phase" == curves ]]; then
    conditions=(gpt full weight-005 weight-010 weight-025 half-weight double-weight smooth-l1 kl mtp)
fi
seed=$((1234 + index % 3))
condition=${conditions[index / 3]}
image=${MANHATTAN_IMAGE:-/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif}
overlay=${MANHATTAN_OVERLAY:-$SCRATCH/nextlat-containers/nextlat.ext3}
export PYTHONPATH="$run_dir/deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR="$run_dir/matplotlib"
singularity exec --nv --overlay "$overlay:ro" "$image" /ext3/nextlat/venv/bin/python \
    -m manhattan.final_evaluation --root "$run_dir" --condition "$condition" --seed "$seed" --phase "$phase"
