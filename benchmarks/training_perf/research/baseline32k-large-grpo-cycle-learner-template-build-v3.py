"""Held genuine learner stage and counters; actual closed K6 inputs stay pending."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def link(path):
    return dict(path=str(path), sha256=sha(path))


def main():
    original = HERE / 'baseline32k-large-grpo-cycle-learner-PREP-TEMPLATE-v1.json'
    value = json.loads(original.read_text())
    value['cost'].update(worker_seconds=3300, controller_seconds=3500, cpu_threads=26,
        learner_CPU_threads=24, host_max_ram_gib=160, total_with_observers_max_ram_gib=168)
    worker = HERE / 'baseline32k-large-grpo-cycle-worker-v3.py'
    controller = HERE / 'baseline32k-large-grpo-cycle-controller-v3.py'
    value.update(worker=link(worker), controller=link(controller),
        job_label='baseline32k-large-grpo-original-learner-v3',
        actual_learner_PREP_path=str(HERE / 'baseline32k-large-grpo-cycle-learner-PREP-v3.json'),
        actual_learner_AP_path=str(HERE / 'baseline32k-large-grpo-cycle-learner-admitted-v3.json'),
        runtime_source_record_path=str(HERE / 'baseline32k-large-grpo-cycle-source-record-v3.json'),
        runtime_admissions_path=str(HERE / 'baseline32k-large-grpo-cycle-admissions-v3.json'),
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(controller), '--run', '--output', '{output}'],
        gpus=list(range(6)), cpu_threads=26, worker_threads=1, max_ram_gib=168,
        timeout_seconds=3600, max_gpu_memory_mib={str(i): 32000 if i in (0, 1, 5) else 24000 for i in range(6)},
        environment={}, kind='diagnostic', diagnostic_timing=True,
        root_authorized_once=True, original_objective_no_reroll_or_shortening=True,
        learner_phase_walltime_and_wholecycle_qualified=False,
        physical_counter_scope='All six reserved GPUs after actual six-rank PID/start/lease closure, with a pre-CUDA worker barrier. Startup and interval edges unknown; bandwith remains a lower bound until actual coverage is joined.',
        decision='Consume only the earned complete original K6 group, preserve original zero-variance skip or genuine AdamW update/export/reload and all-action parity audit. Capture all-six CUPTI and board data through actual learner stage. No collection-only or artificial repeated-update complete-cycle claim.')
    receipt = json.loads((HERE / 'baseline32k-large-grpo-cycle-model-full-content-v1.json').read_text())
    value['checkpoint_identity'].update(full_sha256=receipt['sha256'],
        actual_current_full_content_receipt=link(HERE / 'baseline32k-large-grpo-cycle-model-full-content-v1.json'),
        scope='Fresh actual full23265352448B content proof with stable stat/dev/inode/mtime/ctime; original expected base SHA matched.')
    added = [worker, controller, Path(__file__).resolve(), original,
        HERE / 'baseline32k-large-grpo-cycle-learner-v3.py',
        HERE / 'baseline32k-large-grpo-cycle-counters-v2.py',
        HERE / 'baseline32k-grpo-pm100-collector-v1.cpp',
        HERE / 'baseline32k-grpo-pm100-collector-v1-build/baseline32k-grpo-pm100-collector-v1',
        HERE.parent / 'telemetry.py', HERE / 'e2b_actor_density_v1.py', HERE / 'e2b_owner_snapshot_v2.py']
    value['source_sha256'].update({str(path): sha(path) for path in added})
    # Explicit placeholder inputs cannot be admitted as an actual prepared group.
    assert value['actual_closed_K6_inputs_present'] is False
    output = HERE / 'baseline32k-large-grpo-cycle-learner-PREP-TEMPLATE-v3.json'
    with output.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(default_off=True, held_template=link(output), actual_K6_inputs_pending=True,
        GPU_framework_Docker_calls=0, controller=link(controller), worker=link(worker))))


if __name__ == '__main__': main()
