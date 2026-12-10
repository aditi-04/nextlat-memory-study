#!/usr/bin/env bash
#SBATCH --job-name=nextlat-manhattan
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
set -euo pipefail
: "${MANHATTAN_ROOT:?Use scripts/submit_manhattan.sh}"
export MANHATTAN_SEED=${1:?Set the paired seed}
export MANHATTAN_MODE=${2:-train}
export OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$MANHATTAN_RUN_DIR/matplotlib"
singularity exec --nv --overlay "$MANHATTAN_OVERLAY:ro" "$MANHATTAN_IMAGE" /bin/bash -s <<'CONTAINER'
set -euo pipefail
cd "$MANHATTAN_ROOT"
PY=/ext3/nextlat/venv/bin/python
export PYTHONPATH="$MANHATTAN_RUN_DIR/deps:$MANHATTAN_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export UV_CACHE_DIR="$MANHATTAN_RUN_DIR/uv"
mkdir -p "$MANHATTAN_RUN_DIR"
(
    flock -x 9
    if ! "$PY" -c 'import pyarrow.parquet' >/dev/null 2>&1; then
        /ext3/nextlat/uv/uv pip install --python "$PY" --target "$MANHATTAN_RUN_DIR/deps" --no-deps 'pyarrow==22.0.0'
    fi
    "$PY" -m manhattan.data --cache "$MANHATTAN_RUN_DIR/cache" --out "$MANHATTAN_RUN_DIR/data"
) 9>"$MANHATTAN_RUN_DIR/prepare.lock"
for arm in gpt nextlat; do
    out="$MANHATTAN_RUN_DIR/seed-$MANHATTAN_SEED/$arm"
    if [[ "$MANHATTAN_MODE" == train && ! -f "$out/results.json" ]]; then
        "$PY" -m manhattan.train --algorithm "$arm" --seed "$MANHATTAN_SEED" \
          --data "$MANHATTAN_RUN_DIR/data" --cache "$MANHATTAN_RUN_DIR/cache" --out "$out"
    fi
    if [[ ! -f "$out/diagnostics.json" ]]; then
        "$PY" -m manhattan.diagnostics --run "$out" \
          --data "$MANHATTAN_RUN_DIR/data" --cache "$MANHATTAN_RUN_DIR/cache"
    fi
done
CONTAINER
