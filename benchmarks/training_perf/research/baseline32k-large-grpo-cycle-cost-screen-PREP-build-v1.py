"""Held first-segment diagnostic packet; root supplies genuine closed K6 later."""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def link(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    prior = HERE / 'baseline32k-large-grpo-cycle-learner-PREP-TEMPLATE-v4.json'
    value = json.loads(prior.read_text())
    worker = HERE / 'baseline32k-large-grpo-cycle-cost-screen-worker-v1.py'
    controller = HERE / 'baseline32k-large-grpo-cycle-cost-screen-controller-v1.py'
    spec = importlib.util.spec_from_file_location('held_first_segment_worker', worker)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    value.update(schema='held_original_K6_first_segment_cost_screen_v1',
        worker=link(worker), controller=link(controller), timeout_seconds=900,
        job_label='baseline32k-large-grpo-original-first-segment-cost-screen-v1',
        actual_learner_PREP_path=str(module.PREP), actual_learner_AP_path=str(module.AP),
        actual_original_six_seeds=[2026092900 + i for i in range(6)],
        actual_rank_UPDATE_ARGs_and_original_registry_review_pending=False,
        runtime_source_record_path=None, runtime_admissions_path=None,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(controller), '--run', '--output', '{output}'],
        operation=module.operation(), dispatch_hold_reasons=[
            'Actual final seed5, complete original K6 join and original source-bound prepared_rollouts/proof required.',
            'Root must bind actual input hashes, original complete-K6 denominator/advantages and current full-content checkpoint identity.',
            'Fresh independent diagnostic source/resource review, root AP and inherited exclusive all6 queue leases required.',
            'This packet is a cost/selected-call numerical screen, never a learner update or full-group qualification.'],
        qualification=dict(original_all_action_audit_passed=None, full_group_gradient_qualified=False,
            actual_original_Adam_updates=0, complete_cycles=0, whole_cycle_MFU=None,
            numerical_qualified=False, pilot_training_quality_qualified=False,
            broader_quality_qualified=False),
        decision='Measure only the canonical first real segment and five native T2 padding rows, retaining the genuine complete-K6 objective/q normalization. Capture actual all6 counters and board data; no optimizer, export/reload, all-action/full-gradient or cycle qualification.',
        cost_decision='One original canonical first segment per all6 round, actual selected-q clipped surrogate; measure setup, selected-call parity, forward, backward and partial AVG. No Adam; longest screen only after this result leaves unresolved cost uncertainty.')
    value['original_update']['backward_only'] = True
    value['original_update']['next_policy_version'] = '{diagnostic_no_policy_version_created}'
    value['original_update']['output'] = '{root_fresh_diagnostic_stage_path_not_created_as_checkpoint}'
    value['cost'].update(worker_seconds=830, controller_seconds=880, queue_seconds=900,
        adapter_optimizer_RNG_output_reserve_bytes=0, diagnostic_output_reserve_bytes=256*2**20)
    value['passive_temporal_observation'].update(
        scope='Canonical first call/parity and partial-gradient passes only; actual host brackets plus explicit diagnostic CUDA timing fences.',
        no_added_CUDA_synchronization=False, original_schedule_tuples_and_order_unchanged=True,
        original_schedule_only_first_round_executed=True, per_pass_useful_FLOPs=None,
        averaging='No sustained MFU or whole-cycle qualification from this bounded diagnostic.')
    for path in [worker, controller, Path(__file__).resolve(), prior,
                 HERE / 'baseline32k-large-grpo-cycle-cost-screen-CPU-proof-v1.py',
                 HERE / 'baseline32k-large-grpo-cycle-cost-screen-CPU-proof-v1.json']:
        value['source_sha256'][str(path)] = link(path)['sha256']
    assert value['default_off'] is True and value['dispatch_allowed'] is False
    assert value['actual_closed_K6_inputs_present'] is False
    output = HERE / 'baseline32k-large-grpo-cycle-cost-screen-PREP-TEMPLATE-v1.json'
    with output.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(default_off=True, held=link(output), GPU_framework_calls=0)))


if __name__ == '__main__':
    main()
