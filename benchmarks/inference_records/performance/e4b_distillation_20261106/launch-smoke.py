"""Run one bounded, leased E4B training smoke and preserve its controller receipt."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys

root = Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
lab = Path('/home/kd/Desktop/proj/gemma_swe')
state = Path('/alex/gemma_swe_artifacts/e4b_distillation_20261106')
sources = state / 'sources'
sources.mkdir(exist_ok=True)
source = root / 'benchmarks/training_perf/e4b_distill.py'
pinned = sources / source.name
shutil.copy2(source, pinned)
receipt = dict(source_sha256=hashlib.sha256(pinned.read_bytes()).hexdigest(),
               cost_bound='One eight-update, <=2048-token diagnostic on one UUID-leased5090; 1200s worker /1300s launcher.',
               rationale='CPU checks cannot establish real checkpoint fit, gradients or PEFT export. No task-accuracy claim.')
command = ['systemd-run', '--user', '--scope', '--quiet', '-p', 'MemoryMax=128G', '-p', 'CPUQuota=800%',
           sys.executable, str(lab / 'benchmarks/training_perf/run.py'), '--label',
           'e4b-distill-smoke-20261106-a', '--gpus', '5', '--timeout', '1300', '--',
           sys.executable, str(pinned), '--base', '/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct',
           '--train', str(state / 'windows/train.jsonl'), '--validation', str(state / 'windows/validation.jsonl'),
           '--output', str(state / 'smoke-a'), '--max-steps', '8', '--max-seconds', '1200',
           '--effective-batch', '4', '--smoke-max-tokens', '2048']
receipt['command'] = command
receipt['queue_admission'] = subprocess.run([sys.executable, str(root / 'benchmarks/training_perf/gpu_queue.py'), 'status'],
                                          capture_output=True, text=True, check=True).stdout
(state / 'smoke-controller.json').write_text(json.dumps(receipt, indent=2) + '\n')
with (state / 'smoke-controller.log').open('w') as stream:
    result = subprocess.run(command, cwd=lab, stdout=stream, stderr=subprocess.STDOUT, timeout=1400)
receipt['returncode'] = result.returncode
receipt['queue_completion'] = subprocess.run([sys.executable, str(root / 'benchmarks/training_perf/gpu_queue.py'), 'status'],
                                           capture_output=True, text=True, check=True).stdout
(state / 'smoke-controller.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(dict(returncode=result.returncode, manifest=str(state / 'smoke-a/manifest.json'))))
raise SystemExit(result.returncode)
