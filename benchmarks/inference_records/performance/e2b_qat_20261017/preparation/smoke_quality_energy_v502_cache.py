"""Read-only NVML API smoke; no model, CUDA allocation or GPU experiment."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
from gpu_queue import UUIDS
from inference_adk_quality_energy import measure


if __name__ == '__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    queue = ROOT/'benchmarks/results/training_perf/gpu_queue/status.json'
    before = json.loads(queue.read_text())
    runtime = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/quality_energy_sensor_smoke_v502_cache')
    runtime.mkdir(exist_ok=False)
    child = 'import hashlib; x=bytes(1048576); [hashlib.sha256(x).digest() for _ in range(256)]'
    measure(lambda: subprocess.run([sys.executable, '-B', '-c', child], check=True),
            runtime/'counter_observer', UUIDS)
    result = json.loads((runtime/'counter_observer/energy.json').read_text())
    after = json.loads(queue.read_text())
    summary = dict(passed=result['valid'] and result['controller_completed'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        observer_sha256=result['source_sha256'], exact_selected_boards=UUIDS,
        counter_snapshots=len(result['samples']), CUDA_VISIBLE_DEVICES='',
        queue_before={k:before.get(k) for k in ('utc', 'running', 'pending')},
        queue_after={k:after.get(k) for k in ('utc', 'running', 'pending')},
        scope='CPU1/SCHED_IDLE/CPU26, fixed256MiB SHA256 child and four read-only native '
              'NVML energy snapshots. No Torch/model import, CUDA context/allocation, '
              'GPU workload or GPU lease. Actual counter API/unit/format and complete-child '
              'observer smoke only. Includes existing board activity; no causal workload '
              'energy, quality, performance or whole-evaluation cost qualification.')
    (runtime/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    retained = Path(__file__).parent/'quality_energy_sensor_smoke_v502_cache'
    shutil.copytree(runtime, retained)
    print(json.dumps(dict(passed=summary['passed'], counter_snapshots=4,
                         CUDA_visible=False, GPU_workload_started=False)))
    assert summary['passed'], 'Preserve unsupported/reset/invalid counters; no energy qualification'
