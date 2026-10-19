"""Primary CPU dispatcher: admit one closed audit after its exact parent starts."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
PREP = Path(__file__).resolve().parent / 'mpk_cpu/qwen/native_capture_transport_v26'
QUEUE = ROOT / 'benchmarks/results/training_perf/gpu_queue'
PARENT = 'adk-qwen-native-postconv-mtp5-s6-20261017-v26'
LABEL = 'adk-qwen-native-postconv-closed-audit-20261017-v26'


def main():
    os.sched_setaffinity(0, {31})
    handoff = PREP / 'handoff_v1.json'
    data = json.loads(handoff.read_text())
    sources = dict(data['preparation_sources_sha256'])
    for name in ('audit.py', 'torch_zip.py'):
        base = ROOT / 'benchmarks/training_perf/mpk_staging/qwen/native_capture_closed_audit_v20' / name
        sources[str(base)] = hashlib.sha256(base.read_bytes()).hexdigest()
    for path in (handoff, Path(__file__)):
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    job = dict(label=LABEL, kind='cpu', gpus=[], cpu_threads=1, worker_threads=1,
               max_ram_gib=1, timeout_seconds=850, command=data['closed_CPU_adapter_command'],
               source_sha256=sources,
               decision='CPU-only exact native Qwen parent terminal wait<=720s then independent closed36response/rawMTP/6UUID/source/state/FP8representedFP64 audit<=120s. Parent launch must be observed before submission. No worker reads before terminal, no Torch/CUDA/model/GPU successor; failed/partial captures unqualified and retained. Independent operation inputs only; no currentMTPverification/convrollback/model/fullquality/performance promotion.')
    sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
    from gpu_queue import validate
    validate(job)
    result_path = PREP / 'primary_dispatch_v1.json'
    assert not result_path.exists()
    start = time.monotonic()
    while not (QUEUE / 'jobs' / PARENT / 'launch.json').exists():
        if time.monotonic() - start >= 7200:
            result_path.write_text(json.dumps(dict(submitted=False, reason='Parent launch not observed within7200s', worker_reads=False)) + '\n')
            return 3
        time.sleep(2)
    parent = json.loads((QUEUE / 'jobs' / PARENT / 'job.json').read_text())
    assert parent['label'] == PARENT and parent['gpus'] == list(range(6))
    state = json.loads(subprocess.check_output([sys.executable, str(ROOT / 'benchmarks/training_perf/gpu_queue.py'), 'status'], text=True))
    assert state['sensing_error'] is None and not state['paused']
    path = PREP / 'primary_job_v1.json'
    assert not path.exists()
    path.write_text(json.dumps(job, indent=2) + '\n')
    subprocess.run([sys.executable, str(ROOT / 'benchmarks/training_perf/gpu_queue.py'), 'enqueue', str(path)], check=True, capture_output=True, text=True)
    ready = next(p for p in (QUEUE / 'ready').glob('*.json') if json.loads(p.read_text())['label'] == LABEL)
    ready.rename(ready.with_name('0-a28-c-qwen-native-audit-' + LABEL + '.json'))
    result = dict(submitted=True, label=LABEL, parent=PARENT, parent_launch_observed=True,
                  wait_seconds=time.monotonic()-start, GPU_jobs=0, worker_reads=False)
    result_path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
