#!/usr/bin/env bash
#SBATCH --job-name=nextlat-final-collect
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
workspace="$PWD"
run_dir="${SCRATCH:?Run on NYU Burst}/nextlat-manhattan-v1"
dest="$run_dir/final-manhattan"
label=${1:-latest}
[[ "$label" =~ ^[a-zA-Z0-9-]+$ ]]
local_work=$(mktemp -d "$dest/.collect.XXXXXX")
trap 'rm -rf -- "$local_work"' EXIT
artifact="$local_work/manhattan-final"
raw="$artifact/raw"
mkdir -p "$raw" "$artifact/source"
(
    cd "$run_dir"
    shopt -s nullglob
    paths=(objective-study/seed-{1234,1235,1236}/*.json route-generalization/*.json
           data/manifest.json data/evaluation.json
           seed-{1234,1235,1236}/{gpt,nextlat}/{settings,results,diagnostics}.json
           matched-continuations-and-probe/{summary,inputs}.json final-manhattan/seed-*/*.json
           final-manhattan/*.job logs/manhattan-final-calibration-preflight.txt)
    for p in "${paths[@]}"; do
        if [[ -f "$p" ]]; then cp --parents "$p" "$raw"; fi
    done
)
cp "$workspace"/manhattan/final_{evaluation.py,evaluation.json,report.py} "$artifact/source"
cp "$workspace"/manhattan/{route_cache.py,route_generalization.py,diagnostics.py} "$artifact/source"
cp "$workspace"/scripts/manhattan_final*.sbatch "$artifact/source"
image=${MANHATTAN_IMAGE:-/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif}
overlay=${MANHATTAN_OVERLAY:-$SCRATCH/nextlat-containers/nextlat.ext3}
export OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR="$run_dir/matplotlib"
singularity exec --overlay "$overlay:ro" "$image" /ext3/nextlat/venv/bin/python \
    "$artifact/source/final_report.py" --raw "$raw" --out "$artifact" | tee "$artifact/coverage.json"
assets="$workspace/final-report-assets"
if [[ -f "$assets/REPRODUCIBILITY.md" && -f "$assets/write_evidence_summary.py" ]]; then
    cp "$assets/REPRODUCIBILITY.md" "$artifact/"
    cp "$assets/write_evidence_summary.py" "$artifact/source/"
    singularity exec --overlay "$overlay:ro" "$image" /ext3/nextlat/venv/bin/python         "$artifact/source/write_evidence_summary.py" "$artifact"
fi
tar -czf "$local_work/evidence.tgz" -C "$local_work" manhattan-final
mv "$local_work/evidence.tgz" "$dest/evidence-$label.tgz"
printf 'FINAL_EVIDENCE_READY %s\n' "$dest/evidence-$label.tgz"
