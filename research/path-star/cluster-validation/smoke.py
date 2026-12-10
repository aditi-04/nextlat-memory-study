"""Short paper-width CUDA execution check; not a benchmark-accuracy result."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
job = os.environ['SLURM_JOB_ID']
base = ROOT / 'runs' / f'gpu_smoke_{job}'
base.mkdir(parents=True, exist_ok=False)
c = json.loads((ROOT / 'configs/paper_g5_5.json').read_text())
c.update(train_examples=1024, validation_examples=64, test_examples=64,
         steps=10, eval_every=10, scope='10-step GPU smoke check, not a research result')
config = base / 'smoke.json'
config.write_text(json.dumps(c, indent=2))
timings = {}
for algorithm in ['gpt', 'nextlat']:
    start = time.monotonic()
    subprocess.run([sys.executable, str(ROOT / 'run_pathstar.py'), '--config', str(config),
                    '--algorithm', algorithm, '--device', 'cuda', '--data-dir', str(base / 'data'),
                    '--out', str(base / algorithm)], check=True)
    result = json.loads((base / algorithm / 'results.json').read_text())
    assert result['status'] == 'completed' and result['steps'] == 10
    timings[algorithm] = time.monotonic() - start
record = dict(job=job, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
              seconds_including_startup_and_evaluation=timings, config=c)
(ROOT / 'logs' / 'gpu-smoke-ok.json').write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
print('NEXTLAT_GPU_SMOKE_OK')
