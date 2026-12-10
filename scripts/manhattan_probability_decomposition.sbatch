#!/usr/bin/env bash
#SBATCH --job-name=nextlat-decomposition
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Manhattan workspace}"
: "${SCRATCH:?Run on NYU Burst}"
run_dir="$SCRATCH/nextlat-manhattan-v1"
image=${MANHATTAN_IMAGE:-/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif}
overlay=${MANHATTAN_OVERLAY:-$SCRATCH/nextlat-containers/nextlat.ext3}
export PYTHONPATH="$run_dir/deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$run_dir/matplotlib"
singularity exec --nv --overlay "$overlay:ro" "$image" /ext3/nextlat/venv/bin/python \
    -m manhattan.probability_decomposition --root "$run_dir" --data "$run_dir/data" --cache "$run_dir/cache" \
    --prior "$run_dir/matched-continuations-and-probe" --graph-results "$run_dir/route-preference" \
    --out "$run_dir/probability-decomposition" 1234 1235 1236
