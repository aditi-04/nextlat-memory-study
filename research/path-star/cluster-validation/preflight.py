"""Reject full runs with missing/nonfinite GPU checks or an excessive time estimate."""
import csv
import json
import math
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
algorithm = sys.argv[1]
assert algorithm in ('gpt', 'nextlat')
stamp = json.loads((root / 'logs/gpu-smoke-ok.json').read_text())
run = root / 'runs' / f'gpu_smoke_{stamp["job"]}' / algorithm
result = json.loads((run / 'results.json').read_text())
assert result['status'] == 'completed' and result['steps'] == 10
with (run / 'training.csv').open() as handle:
    rows = list(csv.DictReader(handle))
assert len(rows) == 10
assert all(math.isfinite(float(row[key])) for row in rows
           for key in ('next_token_loss', 'grad_norm'))
seconds_per_step = (float(rows[-1]['seconds_this_session']) -
                    float(rows[0]['seconds_this_session'])) / 9
# Rough screening estimate only: includes the first small validation interval,
# adds 25% headroom plus five minutes for data loading/final evaluation.
estimated_seconds = seconds_per_step * 20000 * 1.25 + 300
print(json.dumps(dict(algorithm=algorithm, smoke_job=stamp['job'],
                     seconds_per_step=seconds_per_step,
                     estimated_hours=estimated_seconds / 3600)), flush=True)
if not 0 < estimated_seconds < 9 * 3600:
    raise SystemExit('Inspect smoke runtime before starting this ten-hour job.')
