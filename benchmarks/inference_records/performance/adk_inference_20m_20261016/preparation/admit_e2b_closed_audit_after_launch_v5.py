"""Primary CPU dispatcher: admit one audit only after its exact GPU parent starts."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
QUEUE = ROOT / 'benchmarks/results/training_perf/gpu_queue'
PERF = ROOT / 'benchmarks/training_perf'
PREP = Path(__file__).resolve().parent
PARENT = 'adk-e2b-32k-mpk-fullgraph-screen-native030-20261017-v4'
LABEL = 'adk-e2b-32k-mpk-fullgraph-closed-audit-20261017-v5'


def main():
    os.sched_setaffinity(0, {31})
    prior = json.loads((QUEUE / 'jobs/adk-e2b-32k-mpk-fullgraph-closed-audit-20261017-v4/job.json').read_text())
    command = prior['command'][:]
    command[command.index('--output-dir') + 1] = str(QUEUE / 'jobs' / LABEL / 'worker')
    sources = dict(prior['source_sha256'])
    sources[str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    job = dict(prior, label=LABEL, command=command, source_sha256=sources)
    job['decision'] += ' Replacement is admitted only after the exact parent launch receipt appears; prior wait-timeout failure is preserved.'
    sys.path.insert(0, str(PERF))
    from gpu_queue import validate
    validate(job)
    output = PREP / 'mpk_cpu/e2b_admission_v1/candidate_v4_closed_audit_dispatch_v5.json'
    assert not output.exists()
    start = time.monotonic()
    while not (QUEUE / 'jobs' / PARENT / 'launch.json').exists():
        if time.monotonic() - start >= 3600:
            output.write_text(json.dumps({'submitted': False, 'reason': 'parent launch not observed in bounded3600s', 'worker_artifacts_read': False}) + '\n')
            return 3
        time.sleep(2)
    parent = json.loads((QUEUE / 'jobs' / PARENT / 'job.json').read_text())
    assert parent['label'] == PARENT and parent['gpus'] == [1]
    state = json.loads(subprocess.check_output([sys.executable, str(PERF / 'gpu_queue.py'), 'status'], text=True))
    assert state['sensing_error'] is None and not state['paused']
    path = PREP / 'mpk_cpu/e2b_admission_v1/candidate_v4_closed_audit_job_v5.json'
    assert not path.exists()
    path.write_text(json.dumps(job, indent=2) + '\n')
    subprocess.run([sys.executable, str(PERF / 'gpu_queue.py'), 'enqueue', str(path)], check=True, capture_output=True, text=True)
    ready = next(p for p in (QUEUE / 'ready').glob('*.json') if json.loads(p.read_text())['label'] == LABEL)
    ready.rename(ready.with_name('0-a28-e2b-audit-' + LABEL + '.json'))
    result = {'submitted': True, 'label': LABEL, 'parent': PARENT, 'parent_launch_observed': True, 'wait_seconds': time.monotonic() - start, 'GPU_jobs': 0, 'worker_artifacts_read': False}
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
