#!/usr/bin/env bash
# Queue GPT after a successful smoke job, then NextLat after successful GPT.
set -euo pipefail
cd "$(dirname "$0")/.."
export NEXTLAT_ROOT=$PWD
NEXTLAT_PREVIOUS=$(cat logs/submitted-smoke.jobid)
NEXTLAT_PREVIOUS=${NEXTLAT_PREVIOUS%%;*}
[[ "$NEXTLAT_PREVIOUS" =~ ^[0-9]+$ ]] || { echo 'Invalid smoke job ID'; exit 1; }
for NEXTLAT_MODE in gpt nextlat; do
    NEXTLAT_RECORD="logs/submitted-$NEXTLAT_MODE.jobid"
    if [[ -e "$NEXTLAT_RECORD" ]]; then
        echo "Existing submission record: $NEXTLAT_RECORD. Inspect it before resubmitting."
        exit 1
    fi
    sbatch --parsable --job-name="nextlat-$NEXTLAT_MODE" --time=10:00:00 \
        --dependency="afterok:$NEXTLAT_PREVIOUS" --kill-on-invalid-dep=yes \
        cluster/job.sbatch "$NEXTLAT_MODE" > "$NEXTLAT_RECORD"
    NEXTLAT_PREVIOUS=$(cat "$NEXTLAT_RECORD")
    NEXTLAT_PREVIOUS=${NEXTLAT_PREVIOUS%%;*}
    printf '%s: %s\n' "$NEXTLAT_MODE" "$NEXTLAT_PREVIOUS"
done
