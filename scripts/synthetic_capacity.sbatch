#!/usr/bin/env bash
#SBATCH --job-name=nextlat-capacity
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-35%2
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Manhattan workspace}"
: "${SCRATCH:?Run on NYU Burst}"
run_dir="$SCRATCH/nextlat-manhattan-v1"
conditions=(cue,gpt,2,0 cue,nextlat,2,0 cue,mtp,2,0 cue,gpt,8,0 cue,nextlat,8,0 cue,mtp,8,0
            cue,gpt,8,2 cue,nextlat,8,2 cue,gpt,8,4 cue,nextlat,8,4 hmm,gpt,8,0 hmm,nextlat,8,0)
index=${SLURM_ARRAY_TASK_ID:?Launch this script as a Slurm array}
seed=$((1601 + index / ${#conditions[@]}))
IFS=, read -r task objective load bits <<< "${conditions[index % ${#conditions[@]}]}"
out="$run_dir/synthetic-capacity/seed-$seed/${task}-${objective}-load${load}-bits${bits}.json"
if [[ -s "$out" ]]; then
    printf 'CAPACITY_RESULT_EXISTS %s\n' "$out"
    exit 0
fi
image=${MANHATTAN_IMAGE:-/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif}
overlay=${MANHATTAN_OVERLAY:-$SCRATCH/nextlat-containers/nextlat.ext3}
export PYTHONPATH="$run_dir/deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$run_dir/matplotlib"
singularity exec --nv --overlay "$overlay:ro" "$image" /ext3/nextlat/venv/bin/python \
    -m memory.capacity_followup --task "$task" --objective "$objective" --load "$load" \
    --bits "$bits" --seed "$seed" --out "$out"
