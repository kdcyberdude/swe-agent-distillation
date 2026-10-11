"""Held original K6 learner with passive per-pass provenance; not an admission."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def link(path):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), sha256=digest)


def main():
    prior = HERE / 'baseline32k-large-grpo-cycle-learner-PREP-TEMPLATE-v3.json'
    value = json.loads(prior.read_text())
    worker = HERE / 'baseline32k-large-grpo-cycle-worker-v4.py'
    controller = HERE / 'baseline32k-large-grpo-cycle-controller-v4.py'
    resident = HERE / 'baseline32k-large-grpo-cycle-resident-v2.py'
    value.update(worker=link(worker), controller=link(controller),
        job_label='baseline32k-large-grpo-original-learner-v4',
        actual_learner_PREP_path=str(HERE / 'baseline32k-large-grpo-cycle-learner-PREP-v4.json'),
        actual_learner_AP_path=str(HERE / 'baseline32k-large-grpo-cycle-learner-admitted-v4.json'),
        runtime_source_record_path=str(HERE / 'baseline32k-large-grpo-cycle-source-record-v4.json'),
        runtime_admissions_path=str(HERE / 'baseline32k-large-grpo-cycle-admissions-v4.json'),
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(controller), '--run', '--output', '{output}'],
        passive_temporal_observation=dict(
            scope='Original resident full-policy passes, all-action parity, real/padding backward and adapter reload checks; actual host clocks include original checks and waits.',
            timestamp_fields=['utc_ns', 'monotonic_ns'], no_added_CUDA_synchronization=True,
            original_schedule_tuples_and_order_unchanged=True, real_segment_lengths_and_action_counts=True,
            padding_excluded_from_useful_work=True, per_pass_useful_FLOPs=None,
            intra_pass_uniform_FLOP_interpolation_permitted=False, GPU_completion_timestamp_claim=False,
            averaging='Use source-joined useful FLOPs only across actual completed pass boundaries spanning at least600seconds, retaining intervening waits. Whole-cycle epochs and scheduling gaps remain separate.'))
    added = [worker, controller, resident, Path(__file__).resolve(), prior,
        HERE / 'baseline32k-large-grpo-cycle-temporal-CPU-proof-v1.py',
        HERE / 'baseline32k-large-grpo-cycle-temporal-CPU-proof-v1.json',
        ROOT / 'grpo_workstation_lab/adapters/qat_serial_segment_schedule_v1.py',
        ROOT / 'grpo_workstation_lab/adapters/qat_recomputed_serial_update_v1.py',
        HERE / 'grpo-fullcycle-large-default-20261011-learner-v1.py']
    value['source_sha256'].update({str(path): link(path)['sha256'] for path in added})
    assert value['actual_closed_K6_inputs_present'] is False
    output = HERE / 'baseline32k-large-grpo-cycle-learner-PREP-TEMPLATE-v4.json'
    with output.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(default_off=True, held_template=link(output), actual_K6_inputs_pending=True,
        GPU_framework_Docker_calls=0, controller=link(controller), worker=link(worker), resident=link(resident))))


if __name__ == '__main__': main()
