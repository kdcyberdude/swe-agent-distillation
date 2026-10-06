"""Read-only partial/final pilot inventory; optional reports are create-only."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
PANEL = LAB / 'experiments/CONTROLLEDRESUM4090PANEL1'
PLAN = LAB / 'reports/controlled_resum_4090_ordered_panel_CPU_plan_v1.json'
PLAN_SHA = 'ffe6c4f34a76c8be5152ab216b20cb694fa213757597e1ee6191d34316dd3cc4'
ARMS = ('append262k', 'recent32k', 'summary32k')
ORDER = [(3, 'append262k'), (3, 'recent32k'), (3, 'summary32k'),
         (4, 'recent32k'), (4, 'summary32k'), (4, 'append262k')]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def capture_cost(path):
    """Growing files are pinned only through their consumed complete-line prefix."""
    totals = {role: {'HTTP_records': 0, 'successful_HTTP_responses': 0,
        'prompt_tokens': 0, 'completion_tokens': 0, 'maximum_prompt_plus_reserved_output': 0}
        for role in ('agent', 'frozen_compactor')}
    if not path.exists():
        return {'present': False, 'totals': totals, 'cost_observation_complete': False}
    h = hashlib.sha256(); count = 0; lines = 0; errors = []
    with path.open('rb') as stream:
        while raw := stream.readline():
            if not raw.endswith(b'\n'):
                break
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                errors.append('Malformed complete JSONL line'); break
            h.update(raw); count += len(raw); lines += 1
            role = row.get('request_kind')
            if role not in totals:
                errors.append('Unclassified HTTP record'); continue
            total = totals[role]; total['HTTP_records'] += 1
            if row.get('http_status') != 200:
                errors.append('Non200/incomplete HTTP record'); continue
            try:
                request_raw, response_raw = row['request_body_utf8'].encode(), row['response_body_utf8'].encode()
                check(hashlib.sha256(request_raw).hexdigest() == row['request_body_sha256']
                    and hashlib.sha256(response_raw).hexdigest() == row['response_body_sha256'], 'Raw HTTP digest mismatch')
                body, response = json.loads(request_raw), json.loads(response_raw)
                prompt = response['prompt_token_ids']; generated = response['choices'][0]['token_ids']
                check(isinstance(prompt, list) and isinstance(generated, list), 'Actual token IDs missing')
                total['successful_HTTP_responses'] += 1
                total['prompt_tokens'] += len(prompt); total['completion_tokens'] += len(generated)
                total['maximum_prompt_plus_reserved_output'] = max(
                    total['maximum_prompt_plus_reserved_output'], len(prompt) + body['max_tokens'])
            except (KeyError, TypeError, ValueError) as error:
                errors.append(str(error))
    return {'present': True, 'totals': totals, 'consumed_complete_line_count': lines,
        'consumed_prefix_bytes': count, 'consumed_prefix_sha256': h.hexdigest(),
        'errors': errors, 'cost_observation_complete': not errors,
        'source_path': str(path.relative_to(ROOT)), 'whole_growing_file_pinned': False}


def readout(*, final=False, additional_budget_seconds=None):
    check(digest(PLAN) == PLAN_SHA, 'Approved panel changed')
    plan = load(PLAN); manifest_path = PANEL / 'manifest.json'
    manifest = load(manifest_path) if manifest_path.exists() else None
    cells = manifest['initial_cells'] if manifest else plan['episode_execution']['worker_queue'][:6]
    check([(x['canonical_task_number'], x['arm']) for x in cells] == ORDER,
        'Task/arm ordering or complete six-cell scope changed')
    pins = {str(PLAN.relative_to(ROOT)): PLAN_SHA, str(Path(__file__).relative_to(ROOT)): digest(Path(__file__))}
    if manifest:
        pins[str(manifest_path.relative_to(ROOT))] = digest(manifest_path)
        check(manifest.get('automatic_full_panel_expansion') is False
            and manifest.get('optimizer_admission') is False, 'Inference-only first stage required')
    records = []
    for index, cell in enumerate(cells):
        directory = Path(cell['output_directory']); terminal = directory / 'controlled_cell_result_v1.json'
        saved = load(terminal) if terminal.exists() else None
        status = saved['status'] if saved else 'pending'
        check(status in ('pending', 'complete', 'timeout', 'error'), 'Unknown saved cell status')
        if saved:
            check((saved['order'], saved['task_number'], saved['arm'], saved['seed']) ==
                (index, cell['canonical_task_number'], cell['arm'], 42), 'Saved cell identity differs')
        record = {'order': index, 'task_number': cell['canonical_task_number'], 'instance_id': cell['instance_id'],
            'arm': cell['arm'], 'seed': 42, 'status': status,
            'qualified_resolved': saved['resolved'] if status == 'complete' else (None if status == 'pending' else False),
            'failed_cell_counted': status in ('timeout', 'error') or (status == 'complete' and not saved['resolved']),
            'episode_elapsed_seconds': saved.get('elapsed_seconds') if saved else None,
            'accepted_compactions': saved.get('accepted_compactions') if saved else None,
            'summary_seconds': (saved.get('context_stats') or {}).get('summary_seconds') if saved else None,
            'error': saved.get('error') if saved else None, 'output_directory': str(directory),
            'actual_HTTP_cost': capture_cost(directory / 'actual_http_calls.jsonl')}
        for name in ('controlled_cell_result_v1.json', 'owned_Docker_cleanup_v1.json', 'server_config.json'):
            path = directory / name
            if path.exists():
                pins[str(path.relative_to(ROOT))] = digest(path)
        if saved:
            check(saved.get('Docker_cleanup_verified') is True, 'Terminal cell lacks owned Docker cleanup')
            record['source_receipt_path'] = str(terminal.relative_to(ROOT))
        records.append(record)
    result_path = PANEL / 'result.json'; result = load(result_path) if result_path.exists() else None
    all_terminal = all(x['status'] != 'pending' for x in records)
    if result:
        check(result['status'] == 'initial_two_controlled_triplets_terminal'
            and len(result['episodes']) == 6 and all_terminal, 'Final controller receipt differs')
        for cell, observed in zip(result['episodes'], records):
            check((cell['order'], cell['status'], cell['task_number'], cell['arm']) ==
                (observed['order'], observed['status'], observed['task_number'], observed['arm']), 'Final ledger/cell receipt disagreement')
        pins[str(result_path.relative_to(ROOT))] = digest(result_path)
    if final:
        check(result is not None and all_terminal, 'Final readout needs all six terminal receipts and the controller result')
        for relative, expected in manifest['source_sha256'].items():
            check(digest(ROOT / relative) == expected, 'Frozen source changed: ' + relative)
        pins.update(manifest['source_sha256'])
    triplets = []
    for number in (3, 4):
        group = {x['arm']: x for x in records if x['task_number'] == number}
        triplets.append({'task_number': number, 'all3_terminal': all(x['status'] != 'pending' for x in group.values()),
            'all3_externally_verified_complete': all(x['status'] == 'complete' for x in group.values()),
            'arm_status': {arm: group[arm]['status'] for arm in ARMS},
            'paired_resolution': {arm: group[arm]['qualified_resolved'] for arm in ARMS}})
    wall = result.get('wall_seconds') if result else None
    observed_episode = [x['episode_elapsed_seconds'] for x in records if isinstance(x['episode_elapsed_seconds'], (int, float))]
    seconds_per_cell = wall / 6 if wall is not None else None
    follow = {'fixed_next_task_order': [8, 19, 30, 2], 'automatic_expansion': False,
        'decision': 'wait_for_all_six_terminal_and_measured_cost', 'root_authorization_required': True,
        'resolved_outcomes_not_used_for_selection': True}
    if result:
        failures = [x for x in records if x['status'] in ('timeout', 'error')]
        long = next(x for x in records if x['task_number'] == 4 and x['arm'] == 'summary32k')
        follow.update(measured_pilot_wall_seconds=wall, measured_mean_cell_seconds_including_controller_overhead=seconds_per_cell,
            next_one_triplet_1800s_policy_bound_seconds=5400,
            next_two_triplets_1800s_policy_bound_seconds=10800,
            measured_six_cell_rate_next_two_triplets_seconds=wall,
            rate_is_forecast_not_bound_or_quality_proof=True,
            measured_long_summary_compactions=long['accepted_compactions'])
        if failures:
            follow['decision'] = 'isolate_recorded_execution_or_capture_failures_before_expansion_keep_failed_cells'
        elif not long['accepted_compactions']:
            follow['decision'] = 'no_actual_long_summary_mechanism_exercised_preserve_pilot_then_root_assess_fixed_next_pair_8_19'
        else:
            follow['decision'] = 'root_may_admit_fixed_next_pair_8_19_after_cost_and_independent_summary_fidelity_check'
        if additional_budget_seconds is not None:
            follow['additional_budget_seconds'] = additional_budget_seconds
            follow['next_two_triplets_fit_hard_episode_bounds_excluding_startup_cleanup'] = additional_budget_seconds >= 10800
    return {'schema_version': 1, 'kind': 'controlled_resum_4090_panel_CPU_readout_v1',
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'CPU_only': True,
        'status': 'final_six_cell_readout' if final else 'partial_read_only_observation',
        'panel_manifest_present': manifest is not None, 'planned_cells': 6,
        'terminal_cells': sum(x['status'] != 'pending' for x in records),
        'pending_cells': sum(x['status'] == 'pending' for x in records),
        'failure_cells_including_unresolved_complete': sum(x['failed_cell_counted'] for x in records),
        'records': records, 'paired_triplets': triplets, 'pilot_wall_seconds': wall,
        'sum_available_episode_seconds': sum(observed_episode), 'episode_duration_records_available': len(observed_episode),
        'cost_denominator_is_all_six_planned_cells_when_terminal': True,
        'episode_sum_is_not_GPU_wall_energy_or_money': True,
        'follow_on_decision': follow, 'original_deadline_already_missed': True,
        'no_unseen_test_or_population_gain_claim': True,
        'strict_actor_learner_qualification': False, 'optimizer_admission': False,
        'raw_model_scores_are_behavior_sampling_density': False,
        'actual_native_all_PP_density_join_claimed': False,
        'source_sha256': pins}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final', action='store_true')
    parser.add_argument('--write-report', type=Path)
    parser.add_argument('--additional-budget-seconds', type=float)
    args = parser.parse_args()
    check(args.additional_budget_seconds is None or
        (math.isfinite(args.additional_budget_seconds) and args.additional_budget_seconds >= 0), 'Finite nonnegative budget required')
    report = readout(final=args.final, additional_budget_seconds=args.additional_budget_seconds)
    if args.write_report:
        path = args.write_report.resolve()
        check(path.parent == LAB / 'reports', 'Report must be a new lab report file')
        with path.open('x') as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')
    print(json.dumps({key: report[key] for key in ('status', 'panel_manifest_present', 'planned_cells',
        'terminal_cells', 'pending_cells', 'failure_cells_including_unresolved_complete', 'pilot_wall_seconds')}
        | {'next_task_order': report['follow_on_decision']['fixed_next_task_order'],
           'decision': report['follow_on_decision']['decision'], 'report_path': str(args.write_report) if args.write_report else None}))


if __name__ == '__main__':
    main()
