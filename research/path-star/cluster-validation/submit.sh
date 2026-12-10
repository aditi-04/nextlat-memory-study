#!/usr/bin/env bash
# Deliberately submits one job per invocation; records its ID to prevent duplicates.
set -euo pipefail
cd "$(dirname "$0")/.."
export NEXTLAT_ROOT=$PWD
NEXTLAT_MODE=${1:?Usage: bash cluster/submit.sh smoke|gpt|nextlat}
case "$NEXTLAT_MODE" in
  smoke) NEXTLAT_LIMIT=00:15:00 ;;
  gpt|nextlat)
    test -f logs/gpu-smoke-ok.json || { echo 'Complete and inspect the GPU smoke job first'; exit 1; }
    NEXTLAT_LIMIT=10:00:00 ;;
  *) echo 'Expected smoke, gpt, or nextlat'; exit 1 ;;
esac
mkdir -p logs
NEXTLAT_RECORD="logs/submitted-$NEXTLAT_MODE.jobid"
if [[ -e "$NEXTLAT_RECORD" ]]; then
    echo "A previous submission is recorded in $NEXTLAT_RECORD. Inspect sacct and its logs before explicitly archiving that record to resubmit."
    cat "$NEXTLAT_RECORD"
    exit 1
fi
sbatch --parsable --job-name="nextlat-$NEXTLAT_MODE" --time="$NEXTLAT_LIMIT" cluster/job.sbatch "$NEXTLAT_MODE" > "$NEXTLAT_RECORD"
cat "$NEXTLAT_RECORD"
