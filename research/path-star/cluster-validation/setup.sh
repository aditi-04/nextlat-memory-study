#!/usr/bin/env bash
# Run in an allocated Cloud Bursting CPU Jupyter terminal, from the project root.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SCRATCH:?Run inside the allocated NYU CPU session, where SCRATCH is defined}"
[[ ${SLURM_JOB_ACCOUNT:-} == csci_ga_3033-134-2026fa ]] || { echo 'Wrong or missing course allocation'; exit 1; }
NEXTLAT_ROOT=$PWD
NEXTLAT_CONTAINER_DIR="$SCRATCH/nextlat-containers"
NEXTLAT_OVERLAY="$NEXTLAT_CONTAINER_DIR/nextlat.ext3"
NEXTLAT_IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
NEXTLAT_TEMPLATE=/share/apps/overlay-fs-ext3/overlay-25GB-500K.ext3.gz
command -v singularity
test -f "$NEXTLAT_IMAGE"
mkdir -p "$NEXTLAT_CONTAINER_DIR" logs
if [[ ! -f "$NEXTLAT_OVERLAY" ]]; then
    test -f "$NEXTLAT_TEMPLATE"
    gzip -dc "$NEXTLAT_TEMPLATE" > "$NEXTLAT_OVERLAY.partial"
    mv "$NEXTLAT_OVERLAY.partial" "$NEXTLAT_OVERLAY"
fi
export NEXTLAT_ROOT
singularity exec --overlay "$NEXTLAT_OVERLAY:rw" "$NEXTLAT_IMAGE" /bin/bash -s <<'CONTAINER'
set -euo pipefail
export UV_INSTALL_DIR=/ext3/nextlat/uv
export UV_NO_MODIFY_PATH=1
export UV_PYTHON_INSTALL_DIR=/ext3/nextlat/python
export UV_CACHE_DIR=/ext3/nextlat/cache
export UV_LINK_MODE=copy
mkdir -p /ext3/nextlat
if [[ ! -x /ext3/nextlat/uv/uv ]]; then
    curl --fail --location --silent --show-error https://astral.sh/uv/install.sh -o /ext3/nextlat/install-uv.sh
    sh /ext3/nextlat/install-uv.sh
fi
if [[ ! -x /ext3/nextlat/venv/bin/python ]]; then
    /ext3/nextlat/uv/uv venv --python 3.12 /ext3/nextlat/venv
fi
cd "$NEXTLAT_ROOT"
/ext3/nextlat/uv/uv pip install --python /ext3/nextlat/venv/bin/python 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
/ext3/nextlat/uv/uv pip install --python /ext3/nextlat/venv/bin/python -r requirements.txt
export MPLCONFIGDIR="$NEXTLAT_ROOT/logs/matplotlib"
/ext3/nextlat/venv/bin/python -m unittest -v test_validation.py
/ext3/nextlat/venv/bin/python prepare_paper.py
/ext3/nextlat/uv/uv pip freeze --python /ext3/nextlat/venv/bin/python > logs/cluster-packages.txt
CONTAINER
printf 'CPU environment and dataset preparation completed. Next: bash cluster/submit.sh smoke\n'
