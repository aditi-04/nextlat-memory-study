#!/usr/bin/env bash
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --export=ALL
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
: "${NEXTLAT_ROOT:?Submit with cluster/submit.sh}"
: "${SCRATCH:?SCRATCH is not defined}"
cd "$NEXTLAT_ROOT"
NEXTLAT_MODE=${1:?Expected smoke, gpt, or nextlat}
export NEXTLAT_MODE
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$NEXTLAT_ROOT/logs/matplotlib"
nvidia-smi
singularity exec --nv --overlay "$SCRATCH/nextlat-containers/nextlat.ext3:ro" \
    /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif /bin/bash -s <<'CONTAINER'
set -euo pipefail
cd "$NEXTLAT_ROOT"
case "$NEXTLAT_MODE" in
  smoke) /ext3/nextlat/venv/bin/python cluster/smoke.py ;;
  gpt|nextlat)
    /ext3/nextlat/venv/bin/python cluster/preflight.py "$NEXTLAT_MODE"
    /ext3/nextlat/venv/bin/python launch_paper.py --algorithm "$NEXTLAT_MODE" ;;
  *) echo 'Unknown job mode'; exit 1 ;;
esac
CONTAINER
echo "NEXTLAT_JOB_OK mode=$NEXTLAT_MODE job=$SLURM_JOB_ID"
