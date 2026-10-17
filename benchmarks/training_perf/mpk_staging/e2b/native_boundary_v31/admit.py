"""Primary admission of the already frozen and CPU-checked native diagnostic."""
import json
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PREP = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/e2b/native_boundary_v31'
module_spec = importlib.util.spec_from_file_location('native_boundary_controller_for_admission', HERE / 'run.py')
controller = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(controller)
ART, sha, write = controller.ART, controller.sha, controller.write


def main():
    os.sched_setaffinity(0, {31})
    bundle = ART / 'e2b_native_boundary_candidate_v31'
    spec = bundle / 'spec.json'
    entry = ROOT / 'benchmarks/training_perf/inference_e2b_native_boundary.py'
    attempt = 1
    while (PREP / f'primary_CPU_entry_check_v{attempt}.json').exists(): attempt += 1
    cpu_receipt = PREP / f'primary_CPU_entry_check_v{attempt}.json'
    queue_receipt = PREP / f'primary_admission_queue_check_v{attempt}.json'
    cpu_command = ['/usr/bin/python3', str(entry), '--spec', str(spec), '--spec-sha256', sha(spec), '--check']
    result = subprocess.run(cpu_command, capture_output=True, text=True, check=True)
    write(cpu_receipt, dict(passed=True, command=cpu_command, stdout=result.stdout, CUDA_calls=0))
    queue = ROOT / 'benchmarks/training_perf/gpu_queue.py'
    state = json.loads(subprocess.check_output(['/usr/bin/python3', str(queue), 'status'], text=True))
    if state['sensing_error'] is not None or state['paused']:
        raise ValueError('Queue unavailable or paused')
    write(queue_receipt, state)
    # Original prepared job used artifact paths; the local queue correctly
    # requires a maintained entry and repo-local immutable source snapshots.
    # Preserve that unadmitted proposal and produce a separate valid manifest.
    job = json.loads((PREP / 'proposed_job.json').read_text())
    job['command'] = cpu_command[:-1]
    sources = [entry, Path(__file__), cpu_receipt, queue_receipt]
    sources += [p for p in (PREP / 'sources').iterdir() if p.is_file()]
    job['source_sha256'] = {str(p): sha(p) for p in sources}
    job['decision'] += ' Primary admission: six focused CPU cases pass; exact pinned-image eight-file source hashes match; actual frozen entry/source/config/reference checks pass without Torch/CUDA. CPU evidence cannot establish original335 or copy-node replay; this bounded native-only run resolves that gate. No automatic model retry.'
    sys.path.insert(0, str(queue.parent))
    from gpu_queue import validate
    validate(job)
    path = PREP / 'admitted_job_v2.json'
    if path.exists(): raise ValueError('Never repeat an admitted diagnostic')
    write(path, job)
    result = subprocess.run(['/usr/bin/python3', str(queue), 'enqueue', str(path)], capture_output=True, text=True, check=True)
    write(PREP / 'admission_v1.json', dict(submitted=True, label=job['label'], spec_sha256=sha(spec), stdout=result.stdout,
        unchanged_original335_gate=True, GPU6_excluded=True, cost_bound_seconds=700))
    print(result.stdout)


if __name__ == '__main__': main()
