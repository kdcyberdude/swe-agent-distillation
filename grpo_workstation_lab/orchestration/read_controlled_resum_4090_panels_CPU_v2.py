"""Read-only fixed-panel costs/outcomes; optional JSON reports are create-only."""
import argparse
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import read_controlled_resum_4090_panel_CPU_v1 as previous

ROOT, LAB = previous.ROOT, previous.LAB
PLAN, PLAN_SHA = previous.PLAN, previous.PLAN_SHA
ARMS = previous.ARMS
digest, load, check, capture_cost = previous.digest, previous.load, previous.check, previous.capture_cost
TASKS = {1: (3, 4), 2: (8, 19), 3: (30, 2)}
RESULT_STATUS = {1: 'initial_two_controlled_triplets_terminal',
                 2: 'next_two_controlled_triplets_terminal',
                 3: 'next_two_controlled_triplets_terminal'}


def expected_cells(panel_number):
    check(panel_number in TASKS, 'Only the three prespecified panel namespaces are supported')
    check(digest(PLAN) == PLAN_SHA, 'Approved fixed panel changed')
    rows = copy.deepcopy(load(PLAN)['episode_execution']['worker_queue'][(panel_number-1)*6:panel_number*6])
    check(len(rows) == 6 and tuple(dict.fromkeys(x['canonical_task_number'] for x in rows)) == TASKS[panel_number],
          'Prespecified task slice differs')
    panel = LAB / f'experiments/CONTROLLEDRESUM4090PANEL{panel_number}'
    for row in rows:
        original = Path(row['output_directory'])
        check(original.is_relative_to(previous.PANEL), 'Original fixed output namespace differs')
        fresh = panel / original.relative_to(previous.PANEL)
        row['output_directory'] = str(fresh.parent / ('attempt_%02d_seed_42' % row['order']))
    return panel, rows


def cell_record(cell, local_order, pins):
    directory = Path(cell['output_directory'])
    terminal = directory / 'controlled_cell_result_v1.json'
    saved = load(terminal) if terminal.exists() else None
    status = saved['status'] if saved else 'pending'
    check(status in ('pending', 'complete', 'timeout', 'error'), 'Unknown saved cell status')
    if saved:
        check((saved['order'], saved['task_number'], saved['arm'], saved['seed']) ==
              (local_order, cell['canonical_task_number'], cell['arm'], 42), 'Saved local cell identity differs')
        check(saved.get('Docker_cleanup_verified') is True, 'Terminal cell lacks owned Docker cleanup')
    stats = (saved.get('context_stats') or {}) if saved else {}
    record = {'order': local_order, 'original_plan_order': cell['order'],
        'task_number': cell['canonical_task_number'], 'instance_id': cell['instance_id'],
        'partition': cell['partition'], 'arm': cell['arm'], 'seed': 42, 'status': status,
        'qualified_resolved': saved['resolved'] if status == 'complete' else (None if status == 'pending' else False),
        'failed_cell_counted': status in ('timeout', 'error') or (status == 'complete' and not saved['resolved']),
        'episode_elapsed_seconds': saved.get('elapsed_seconds') if saved else None,
        'accepted_compactions': saved.get('accepted_compactions') if saved else None,
        'summary_requests': saved.get('summary_requests') if saved else None,
        'model_calls': saved.get('model_calls') if saved else None,
        'action_tokens': saved.get('action_tokens') if saved else None,
        'summary_seconds': stats.get('summary_seconds'), 'context_stats': stats,
        'source_snapshot': {key: saved.get(key) for key in ('snapshot_head', 'base_commit',
            'model_revision', 'harness_version', 'grader_version', 'grader_image_id')} if saved else None,
        'error': saved.get('error') if saved else None, 'output_directory': str(directory),
        'actual_HTTP_cost': capture_cost(directory / 'actual_http_calls.jsonl')}
    for name in ('controlled_cell_result_v1.json', 'owned_Docker_cleanup_v1.json', 'server_config.json',
                 'result.json', 'context_stats.json'):
        path = directory / name
        if path.exists(): pins[str(path.relative_to(ROOT))] = digest(path)
    if saved and status == 'complete':
        check(digest(directory / 'result.json') == saved['result_sha256'], 'Verified episode result changed')
    if saved: record['source_receipt_path'] = str(terminal.relative_to(ROOT))
    return record


def readout(panel_number=2, *, final=False, additional_budget_seconds=None):
    panel, expected = expected_cells(panel_number)
    manifest_path = panel / 'manifest.json'
    manifest = load(manifest_path) if manifest_path.exists() else None
    pins = {str(PLAN.relative_to(ROOT)): PLAN_SHA,
        str(Path(__file__).relative_to(ROOT)): digest(Path(__file__)),
        str(Path(previous.__file__).relative_to(ROOT)): digest(Path(previous.__file__))}
    if manifest:
        cells = manifest['initial_cells']
        keys = ('order', 'canonical_task_number', 'instance_id', 'partition', 'arm', 'seed', 'output_directory')
        check(len(cells) == 6 and all(tuple(x[k] for k in keys) == tuple(y[k] for k in keys)
              for x, y in zip(cells, expected)), 'Fixed complete six-cell scope/order differs')
        check(manifest.get('automatic_full_panel_expansion') is False and manifest.get('optimizer_admission') is False,
              'Inference-only bounded stage required')
        pins[str(manifest_path.relative_to(ROOT))] = digest(manifest_path)
    else:
        cells = expected
    records = [cell_record(cell, index, pins) for index, cell in enumerate(cells)]
    result_path = panel / 'result.json'
    result = load(result_path) if result_path.exists() else None
    all_terminal = all(x['status'] != 'pending' for x in records)
    if result:
        check(result['status'] == RESULT_STATUS[panel_number] and len(result['episodes']) == 6 and all_terminal,
              'Final controller receipt differs')
        for cell, observed in zip(result['episodes'], records):
            check((cell['order'], cell['status'], cell['task_number'], cell['arm']) ==
                  (observed['order'], observed['status'], observed['task_number'], observed['arm']),
                  'Final ledger/cell receipt disagreement')
        pins[str(result_path.relative_to(ROOT))] = digest(result_path)
    if final:
        check(manifest is not None and result is not None and all_terminal,
              'Final readout needs admission, all six terminal receipts, and the controller result')
        for relative, expected_sha in manifest['source_sha256'].items():
            check(digest(ROOT / relative) == expected_sha, 'Frozen source changed: ' + relative)
        pins.update(manifest['source_sha256'])
    triplets = []
    for number in TASKS[panel_number]:
        group = {x['arm']: x for x in records if x['task_number'] == number}
        check(set(group) == set(ARMS), 'Complete planned arm denominator required')
        triplets.append({'task_number': number, 'instance_id': group[ARMS[0]]['instance_id'],
            'all3_terminal': all(x['status'] != 'pending' for x in group.values()),
            'all3_externally_verified_complete': all(x['status'] == 'complete' for x in group.values()),
            'arm_status': {arm: group[arm]['status'] for arm in ARMS},
            'paired_resolution': {arm: group[arm]['qualified_resolved'] for arm in ARMS}})
    wall = result.get('wall_seconds') if result else None
    summary_count = sum(x['accepted_compactions'] or 0 for x in records if x['arm'] == 'summary32k')
    follow = {'fixed_next_task_order': [number for p in range(panel_number+1, 4) for number in TASKS[p]],
        'automatic_expansion': False, 'root_authorization_required': True,
        'resolved_outcomes_not_used_for_selection': True, 'measured_summary_compactions': summary_count,
        'decision': 'wait_for_all_six_terminal_and_measured_cost'}
    if result:
        follow.update(measured_pilot_wall_seconds=wall, measured_mean_cell_seconds_including_controller_overhead=wall/6,
            next_two_triplets_1800s_policy_bound_seconds=10800,
            measured_six_cell_rate_next_two_triplets_seconds=wall,
            rate_is_forecast_not_bound_or_quality_proof=True)
        follow['decision'] = ('preserve_failures_and_isolate_execution_or_capture_errors_before_expansion'
            if any(x['status'] in ('timeout', 'error') or x['actual_HTTP_cost'].get('errors') for x in records)
            else 'fixed_inference_panel_complete_without_population_or_learning_gain_claim' if panel_number == 3
            else 'root_assess_fixed_next_pair_after_measured_cost_and_summary_fidelity_if_exercised')
    if additional_budget_seconds is not None:
        follow.update(additional_budget_seconds=additional_budget_seconds,
            next_two_triplets_fit_hard_episode_bounds_excluding_startup_cleanup=additional_budget_seconds >= 10800)
    return {'schema_version': 2, 'kind': 'controlled_resum_4090_panel_CPU_readout_v2',
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'CPU_only': True, 'panel_number': panel_number,
        'status': 'final_six_cell_readout' if final else 'partial_read_only_observation',
        'panel_manifest_present': manifest is not None, 'planned_cells': 6,
        'terminal_cells': sum(x['status'] != 'pending' for x in records),
        'pending_cells': sum(x['status'] == 'pending' for x in records),
        'failure_cells_including_unresolved_complete': sum(x['failed_cell_counted'] for x in records),
        'records': records, 'paired_triplets': triplets, 'pilot_wall_seconds': wall,
        'sum_available_episode_seconds': sum(x['episode_elapsed_seconds'] or 0 for x in records),
        'per_arm_descriptive_outcomes': arm_outcomes(records),
        'cost_denominator_is_all_six_planned_cells_when_terminal': True,
        'episode_sum_is_not_GPU_wall_energy_or_money': True, 'follow_on_decision': follow,
        'original_actor_owner': manifest.get('original_actor_owner') if manifest else None,
        'server_config_sha256': manifest.get('server_config_sha256') if manifest else None,
        'original_deadline_already_missed': True, 'no_unseen_test_or_population_gain_claim': True,
        'strict_actor_learner_qualification': False, 'optimizer_admission': False,
        'raw_model_scores_are_behavior_sampling_density': False,
        'actual_native_all_PP_density_join_claimed': False, 'source_sha256': pins}


def arm_outcomes(records):
    return {arm: {'planned_cells': sum(x['arm'] == arm for x in records),
        'terminal_cells': sum(x['arm'] == arm and x['status'] != 'pending' for x in records),
        'externally_verified_resolved': sum(x['arm'] == arm and x['qualified_resolved'] is True for x in records),
        'failed_cells_including_unresolved_complete': sum(x['arm'] == arm and x['failed_cell_counted'] for x in records)}
        for arm in ARMS}


def aggregate(*, final=False):
    reports = [readout(number, final=final) for number in (1, 2, 3)]
    admitted = [x for x in reports if x['panel_manifest_present']]
    if admitted:
        check(all(x['original_actor_owner'] == admitted[0]['original_actor_owner'] and
                  x['server_config_sha256'] == admitted[0]['server_config_sha256'] for x in admitted),
              'Warm actor identity/config changed across controlled panels')
    records = [dict(row, panel_number=report['panel_number'], panel_admitted=report['panel_manifest_present'])
               for report in reports for row in report['records']]
    check([x['original_plan_order'] for x in records] == list(range(18)), 'Fixed original18-cell denominator differs')
    totals = {role: {key: sum(row['actual_HTTP_cost']['totals'][role][key] for row in records)
              for key in ('HTTP_records', 'successful_HTTP_responses', 'prompt_tokens', 'completion_tokens')}
              for role in ('agent', 'frozen_compactor')}
    pins = {}
    for report in reports:
        for relative, sha in report['source_sha256'].items():
            check(relative not in pins or pins[relative] == sha, 'Source pin conflict across panels')
            pins[relative] = sha
    return {'schema_version': 2, 'kind': 'controlled_resum_4090_fixed18_CPU_readout_v2',
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'CPU_only': True,
        'status': 'final_eighteen_cell_readout' if final else 'partial_fixed_scope_read_only_observation',
        'planned_cells': 18, 'admitted_panels': [x['panel_number'] for x in admitted],
        'terminal_cells': sum(x['terminal_cells'] for x in reports),
        'pending_cells': sum(x['pending_cells'] for x in reports),
        'failure_cells_including_unresolved_complete': sum(x['failed_cell_counted'] for x in records),
        'records': records, 'paired_triplets': [x for report in reports for x in report['paired_triplets']],
        'per_arm_descriptive_outcomes': arm_outcomes(records),
        'per_panel_wall_seconds': {str(x['panel_number']): x['pilot_wall_seconds'] for x in reports},
        'sum_observed_terminal_panel_wall_seconds': sum(x['pilot_wall_seconds'] or 0 for x in reports),
        'sum_available_episode_seconds': sum(x['sum_available_episode_seconds'] for x in reports),
        'HTTP_cost_totals': totals, 'accepted_compactions': sum(x['accepted_compactions'] or 0 for x in records),
        'cost_and_quality_denominator_is_all18_prespecified_cells': True, 'automatic_expansion': False,
        'no_unseen_test_population_or_learning_gain_claim': True, 'optimizer_admission': False,
        'strict_actor_learner_qualification': False, 'raw_model_scores_are_behavior_sampling_density': False,
        'actual_native_all_PP_density_join_claimed': False, 'original_deadline_already_missed': True,
        'source_sha256': pins}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', type=int, choices=(1, 2, 3), default=2)
    parser.add_argument('--aggregate', action='store_true')
    parser.add_argument('--final', action='store_true')
    parser.add_argument('--write-report', type=Path)
    parser.add_argument('--additional-budget-seconds', type=float)
    args = parser.parse_args()
    check(args.additional_budget_seconds is None or
          (math.isfinite(args.additional_budget_seconds) and args.additional_budget_seconds >= 0),
          'Finite nonnegative budget required')
    report = aggregate(final=args.final) if args.aggregate else readout(args.panel, final=args.final,
        additional_budget_seconds=args.additional_budget_seconds)
    if args.write_report:
        path = args.write_report.resolve()
        check(path.parent == LAB / 'reports', 'Report must be a new lab report file')
        with path.open('x') as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')
    print(json.dumps({key: report[key] for key in ('status', 'planned_cells', 'terminal_cells', 'pending_cells',
        'failure_cells_including_unresolved_complete')} | {'report_path': str(args.write_report) if args.write_report else None}))


if __name__ == '__main__': main()
