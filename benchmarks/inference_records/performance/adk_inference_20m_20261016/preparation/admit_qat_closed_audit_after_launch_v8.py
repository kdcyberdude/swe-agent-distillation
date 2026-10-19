"""Primary CPU-only admission of the sealed QAT auditor after its parent starts."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
PREP = Path(__file__).resolve().parent
QUEUE = ROOT / 'benchmarks/results/training_perf/gpu_queue'
PERF = ROOT / 'benchmarks/training_perf'
PARENT = 'adk-qat-original-task126-stage4-sm120-20261017-v7'
LABEL = 'adk-qat-original-task126-closed-audit-20261017-v7'


def main():
    os.sched_setaffinity(0, {31})
    handoff = PREP / 'mpk_cpu/qat/closed_audit_v7/handoff_v1.json'
    h = json.loads(handoff.read_text())
    command = h['command'][:]
    assert command[1] == '-B'
    del command[1]
    command[1] = str(PERF / 'mpk_staging/qat/closed_audit_v7/queued_audit.py')
    paths = [Path(p) for p in h['sources']]
    paths += [Path(h['parser_source']), handoff, Path(__file__).resolve(),
              PERF / 'mpk_staging/qat/closed_audit_v7/queued_audit.py',
              PERF / 'mpk_staging/qat/closed_audit_v7/audit.py']
    sources = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    assert all(sources[p] == digest for p, digest in h['sources'].items())
    assert sources[h['parser_source']] == h['parser_sha256']
    job = dict(label=LABEL, kind='cpu', gpus=[], cpu_threads=1,
               worker_threads=1, max_ram_gib=2, timeout_seconds=560,
               command=command, source_sha256=sources,
               decision='CPU-only closed original-QAT audit: wait only exact parent receipt<=420s, then independent BF16/FP64/two-Task126 raw trace audit<=120s. No worker reads before terminal; no Torch/CUDA/model/GPU successor. Failures retained; no model/quality/performance promotion.')
    sys.path.insert(0, str(PERF))
    from gpu_queue import validate
    validate(job)
    started = time.monotonic()
    result_path = PREP / 'mpk_cpu/qat/closed_audit_v7/primary_dispatch_v2.json'
    assert not result_path.exists()
    while not (QUEUE / 'jobs' / PARENT / 'launch.json').exists():
        if time.monotonic() - started >= 7200:
            result_path.write_text(json.dumps({'submitted': False, 'reason': 'bounded parent launch wait expired', 'worker_artifacts_read': False}) + '\n')
            return 3
        time.sleep(2)
    parent = json.loads((QUEUE / 'jobs' / PARENT / 'job.json').read_text())
    assert parent['label'] == PARENT and parent['gpus'] == [1]
    state = json.loads(subprocess.check_output([sys.executable, str(PERF / 'gpu_queue.py'), 'status'], text=True))
    assert state['sensing_error'] is None and not state['paused']
    path = PREP / 'mpk_cpu/qat/closed_audit_v7/primary_job_v2.json'
    assert not path.exists()
    path.write_text(json.dumps(job, indent=2) + '\n')
    subprocess.run([sys.executable, str(PERF / 'gpu_queue.py'), 'enqueue', str(path)], check=True, capture_output=True, text=True)
    ready = next((p for p in (QUEUE / 'ready').glob('*.json') if json.loads(p.read_text())['label'] == LABEL), None)
    if ready is not None:
        ready.rename(ready.with_name('0-a28-c-qat-audit-' + LABEL + '.json'))
    result = {'submitted': True, 'label': LABEL, 'parent': PARENT,
              'parent_launch_observed': True, 'wait_seconds': time.monotonic() - started,
              'GPU_jobs': 0, 'worker_artifacts_read': False}
    result_path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
