#!/usr/bin/env bash
#SBATCH --job-name=nextlat-repeat-pairs
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=9G
#SBATCH --time=00:30:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Manhattan evaluation workspace}"
run_dir="${SCRATCH:?Run on NYU Burst}/nextlat-manhattan-v1"
out="$run_dir/final-manhattan/rank-audit"
id=${SLURM_ARRAY_TASK_ID:?Use a Slurm array index}
[[ "$id" =~ ^[0-5]$ ]]
arms=(gpt nextlat)
arm=${arms[id % 2]}
seed=$((1234 + id / 2))
[[ ! -s "$out/geometry-$seed-$arm.json" ]] || exit 0
image=${MANHATTAN_IMAGE:-/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif}
overlay=${MANHATTAN_OVERLAY:-$SCRATCH/nextlat-containers/nextlat.ext3}
export PYTHONPATH="$run_dir/deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR="$run_dir/matplotlib"
SINGULARITYENV_PYTHONPATH="$PYTHONPATH" singularity exec --bind "$SCRATCH:$SCRATCH" --overlay "$overlay:ro" "$image" /ext3/nextlat/venv/bin/python \
    final-rank-audit/score_repeated_pairs.py --root "$run_dir" --out "$out" \
    --pair-file final-rank-audit/repeated_destination_pairs.json --arm "$arm" \
    --seed "$seed" --threads "$SLURM_CPUS_PER_TASK"
