"""Prepare the next actual counter-only job; root review/admission stays pending."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    assert os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    worker = HERE / 'baseline32k-large-grpo-cycle-counter-preflight-v1.py'
    sources = [worker, Path(__file__).resolve(), HERE / 'baseline32k-large-grpo-cycle-counters-v2.py',
        HERE / 'baseline32k-grpo-pm100-collector-v1.cpp',
        HERE / 'baseline32k-grpo-pm100-collector-v1-build/baseline32k-grpo-pm100-collector-v1',
        HERE / 'e2b_actor_density_v1.py', HERE / 'e2b_owner_snapshot_v2.py',
        HERE.parent / 'gpu_queue.py', ROOT / 'benchmarks/gpu_setup/run.py']
    output = HERE / 'baseline32k-large-grpo-cycle-counter-preflight-PREP-v1.json'
    admitted = HERE / 'baseline32k-large-grpo-cycle-counter-preflight-admitted-v1.json'
    held = dict(default_off=True, dispatch_allowed=False,
        job_label='baseline32k_large_grpo_counter_only_preflight_v1',
        command=['/usr/bin/python3', str(worker), '--run', '--plan', str(admitted), '--output', '{output}'],
        gpus=list(range(6)), cpu_threads=2, worker_threads=1, max_ram_gib=4,
        timeout_seconds=480, max_gpu_memory_mib={str(i): 2048 for i in range(6)}, environment={},
        kind='diagnostic', diagnostic_timing=True, root_authorized_once=True,
        decision='Test actual driver/CUPTI startup under the uncapped leased outer parent on all six physical cards before another full service startup. Use the same3300s cap/single-UUID observer contract; sample10s after all ready, then finalize. No training speed or quality result.',
        source_sha256={str(path): sha(path) for path in sources},
        root_remaining='Review these sources, admit this exact held plan, enqueue only when the controlled six-card lease is available.')
    with output.open('x') as stream:
        json.dump(held, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(default_off=True, prepared=dict(path=str(output), sha256=sha(output)),
        root_review_admission_pending=True, GPU_Docker_counter_processes=0)))


if __name__ == '__main__': main()
