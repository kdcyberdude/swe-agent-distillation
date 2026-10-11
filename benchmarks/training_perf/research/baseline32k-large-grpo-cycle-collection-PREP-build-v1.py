"""Materialize a held six-card collector from root's actual original phase AP.

This writes default-off metadata only. It does not grant review or queue work.
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUTPUT = HERE / 'baseline32k-large-grpo-cycle-collection-PREP-v1.json'
AP = HERE / 'baseline32k-large-grpo-cycle-collection-admitted-v1.json'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collector-plan', type=Path, required=True)
    args = parser.parse_args()
    original = json.loads(args.collector_plan.read_text())
    assert original['task'] == dict(task_number=8, instance_id='requests_7505', partition='train')
    assert original['epoch_index'] == 0 and original['bounded_attempt_index'] == 0
    assert original['default_off'] is False and original['dispatch_admitted'] is True
    assert original['pending_attempt_indices'] == list(range(6))
    sources = {**original['source_sha256'], str(args.collector_plan.resolve()): sha(args.collector_plan)}
    additional = [Path(__file__).resolve(), HERE / 'baseline32k-large-grpo-cycle-collection-parent-v1.py',
        HERE / 'baseline32k-large-grpo-cycle-counters-v1.py',
        HERE / 'baseline32k-grpo-pm100-collector-v1.cpp',
        HERE / 'baseline32k-grpo-pm100-collector-v1-build/baseline32k-grpo-pm100-collector-v1',
        HERE / 'e2b_actor_density_v1.py', HERE / 'e2b_owner_snapshot_v2.py',
        HERE.parent / 'telemetry.py', HERE.parent / 'gpu_queue.py',
        ROOT / 'benchmarks/gpu_setup/run.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/pynvml.py']
    sources.update({str(path): sha(path) for path in additional})
    held = dict(default_off=True, dispatch_allowed=False, epoch_index=0,
        job_label='baseline32k_large_grpo_original_collection_v1',
        original_collector_admitted_plan=dict(path=str(args.collector_plan.resolve()), sha256=sha(args.collector_plan)),
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(additional[1]), '--run',
                 '--plan', str(AP), '--output', '{output}'],
        gpus=list(range(6)), cpu_threads=26, worker_threads=1, max_ram_gib=152,
        timeout_seconds=3600, max_gpu_memory_mib={str(i): 30000 if i == 5 else 23000 for i in range(6)},
        environment={}, kind='diagnostic', diagnostic_timing=True, root_authorized_once=True,
        decision='Earn the next canonical original TRAIN8 outcomes with original four-card actor/summary and all six reserved-card counters/board telemetry. Preserve partial prefixes/failures. Root closes actual CURRENT/K6 provenance before a genuine learner update; this collection alone cannot qualify a whole GRPO cycle.',
        complete_cycle_qualified=False, source_sha256=dict(sorted(sources.items())),
        root_remaining='Bind actual local source review, admit this exact PREP and queue it. No source or original phase AP changes after dispatch.')
    with OUTPUT.open('x') as stream:
        json.dump(held, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(default_off=True, prepared=dict(path=str(OUTPUT), sha256=sha(OUTPUT)),
        command=held['command'], root_admission_pending=True, GPU_Docker_counter_processes=0)))


if __name__ == '__main__':
    main()
