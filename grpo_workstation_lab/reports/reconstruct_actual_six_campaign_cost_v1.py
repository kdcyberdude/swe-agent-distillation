"""Create-only cost reconstruction from ROOT projections and small saved metadata."""
import hashlib
import json
from datetime import datetime
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
PINS = {}


def load(path):
    path = Path(path)
    raw = path.read_bytes()
    PINS[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def stamp(value):
    parsed = datetime.fromisoformat(value)
    assert parsed.utcoffset() is not None
    return parsed


def seconds(start, end):
    value = (stamp(end) - stamp(start)).total_seconds()
    assert value >= 0
    return value


def merged_seconds(intervals):
    merged = []
    for start, end in sorted((stamp(a), stamp(b)) for a, b in intervals):
        assert end >= start
        if merged and start <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], end)
        else: merged.append([start, end])
    return sum((end - start).total_seconds() for start, end in merged)


def card_ledger(rows, ends):
    cards = {}
    for row in rows:
        end = ends.get(row['id'])
        if end is None: continue
        for uuid in row['gpu_uuids']:
            cards.setdefault(uuid, []).append((row['started_utc'], end))
    return {uuid: merged_seconds(intervals) for uuid, intervals in cards.items()}


def phase(name):
    if 'CURRENT' in name: return 'separate_controlled_CURRENT_diagnostic'
    if name.startswith('RESUMNATIVEK6UPDATE'): return 'original_update_load_audit_backward_step_export'
    if name.startswith('RESUMNATIVEK6RESTORE'): return 'original_fresh_load_state_score_restore'
    if 'FINAL' in name: return 'final_evaluation_serving_setup_warm_capture_gaps'
    if name in ('RESUMHEADUPDATEDP1', 'RESUMFROZENP1'): return 'original_P1_native_serving_sync'
    if name.startswith(('RESUMHEAD', 'RESUMFROZEN')): return 'training_serving_setup_collection_audit_gaps'
    if name == 'FRESHHEADPP1THREEFASTAPI5ITER2': return 'failed_original_group2_collector'
    if name.startswith('FRESHHEAD'): return 'training_CPU_Docker_collector_borrowed_GPU_owners'
    if name.startswith('PAIRINTERNAL'): return 'final_CPU_Docker_collector_borrowed_GPU_owners'
    raise ValueError(name)


def main():
    output = LAB / 'reports/actual_six_campaign_cost_reconstruction_v1.json'
    assert not output.exists()
    previous = load(LAB / 'reports/actual_six_cycle_reproduction_cost_quality_v1.json')
    usage = load(LAB / 'reports/ROOT_actual_final_eight_evaluation_HTTP_usage_cost_projection_v1.json')
    leases = load(LAB / 'reports/ROOT_historical_ended_training_evaluation_lease_projection_v1.json')
    speed = load(LAB / 'reports/ROOT_actual_native_CURRENT_FAST2_shared_host_MLP_stream_cycle_qualification_v1.json')
    assert usage['status'] == 'pass' and usage['source_hashes_exact'] and leases['only_ended_leases']
    rows = leases['rows']
    assert len(rows) == 53 and len({row['id'] for row in rows}) == 53
    by_id = {row['id']: row for row in rows}
    original = [row for row in rows if 'CURRENT' not in row['id']]
    diagnostic = [row for row in rows if 'CURRENT' in row['id']]
    exact_ends = {row['id']: row.get('ended_utc') for row in rows}
    missing = [row['id'] for row in rows if not row.get('ended_utc')]
    upper_ends = dict(exact_ends)
    proxy_ends = dict(exact_ends)
    missing_receipts = {}
    for name in missing:
        directory = LAB / 'experiments' / name
        terminal_name = ('root_actual_terminal_before_BASE_cache_partial_v1.json' if name in
            ('RESUMHEADUPDATEDP1', 'RESUMFROZENP1') else 'root_actual_terminal_before_first_update_v1.json')
        terminal = load(directory / terminal_name)
        assert terminal['lease_reconciled_exactly'] is True
        proxy_ends[name] = terminal['UTC']
        if name in ('RESUMHEADUPDATEDP1', 'RESUMFROZENP1'):
            reconciliation = load(directory / 'root_actual_lease_reconciled_before_BASE_cache_v2.json')
            assert reconciliation['exact_active_lab_job_removed'] is True
            upper_ends[name] = reconciliation['UTC']
        else:
            upper_ends[name] = by_id['RESUMNATIVEK6UPDATE1']['started_utc']
        missing_receipts[name] = {'terminal_observation_proxy_UTC': proxy_ends[name],
            'conservative_reconciled_end_upper_UTC': upper_ends[name], 'exact_end_known': False,
            'duration_lower_seconds': 0, 'duration_upper_seconds': seconds(by_id[name]['started_utc'], upper_ends[name])}
    update_manifest = load(LAB / 'experiments/RESUMNATIVEK6UPDATE1/manifest.json')
    request = update_manifest['resource_request']
    uuids = request['gpu_uuids']
    assert request['physical_gpu_indices'] == list(range(6)) and len(uuids) == 6
    physical = dict(zip(uuids, range(6)))
    assert all(set(row['gpu_uuids']) <= set(uuids) for row in rows)
    original_exact = card_ledger(original, exact_ends)
    original_upper = card_ledger(original, upper_ends)
    original_proxy = card_ledger(original, proxy_ends)
    per_card = [{'physical_GPU': physical[uuid], 'GPU_type': 'RTX5090' if physical[uuid] in (0, 1, 5) else 'RTX4090',
        'known_complete_reservation_seconds': original_exact.get(uuid, 0),
        'full_selected_scope_reservation_seconds_lower': original_exact.get(uuid, 0),
        'full_selected_scope_reservation_seconds_upper': original_upper.get(uuid, 0),
        'terminal_observation_proxy_seconds_not_exact': original_proxy.get(uuid, 0),
        'sampled_busy_seconds': None} for uuid in uuids]
    phase_ledger = []
    for label in sorted({phase(row['id']) for row in original}):
        selected = [row for row in original if phase(row['id']) == label]
        low, high = card_ledger(selected, exact_ends), card_ledger(selected, upper_ends)
        phase_ledger.append({'phase': label, 'owner_IDs': [row['id'] for row in selected],
            'known_exact_card_hours': sum(low.values()) / 3600,
            'selected_scope_card_hours_lower': sum(low.values()) / 3600,
            'selected_scope_card_hours_upper': sum(high.values()) / 3600,
            'physical_card_seconds_lower': {str(physical[k]): v for k, v in low.items()},
            'physical_card_seconds_upper': {str(physical[k]): v for k, v in high.items()}})
    first = by_id['FRESHHEADK6FASTAPI5BOOT3']['started_utc']
    p6 = by_id['RESUMNATIVEK6RESTOREV6P6']['ended_utc']
    final = load(LAB / 'experiments/PAIRINTERNALFINALBOOT3B/root_actual_natural_terminal_paired_internal_v1.json')['UTC']
    start_setup = min(row['started_utc'] for row in original)
    final_reservation_end = max(upper_ends[row['id']] for row in original)
    training = previous['training_totals']['HTTP_usage']
    training_total = {k: sum(training[role][k] for role in training) for k in ('HTTP_calls', 'prompt_tokens', 'completion_tokens', 'total_tokens')}
    evaluation = usage['usage_by_request_kind']
    eval_total = {k: sum(evaluation[role][k] for role in evaluation) for k in ('HTTP_calls', 'prompt_tokens', 'completion_tokens', 'total_tokens')}
    failures = [{'id': name, 'original_campaign': 'CURRENT' not in name,
        'reserved_owner_wall_seconds': seconds(by_id[name]['started_utc'], by_id[name]['ended_utc']),
        'reserved_card_hours': seconds(by_id[name]['started_utc'], by_id[name]['ended_utc']) * len(by_id[name]['gpu_uuids']) / 3600,
        'extra_tokens_beyond_retained_attempts': 0 if name == 'PAIRINTERNALFINALBOOT3A' else None}
        for name in ('FRESHHEADPP1THREEFASTAPI5ITER2', 'PAIRINTERNALFINALBOOT3A', 'RESUMNATIVEK6UPDATECURRENTFAST1')]
    prelaunch = load(speed['inputs']['failed_FAST2_prelaunch']['path'])
    failures.append({'id': 'FAST2_V5_prelaunch_readiness_schema_refusal', 'original_campaign': False,
        'CPU_controller_wall_seconds': seconds(prelaunch['start']['UTC'], prelaunch['end']['UTC']),
        'reserved_card_hours': 0, 'new_rollouts': 0})
    value = {'kind': 'actual_six_campaign_cost_reconstruction_v1', 'status': 'source_backed_reconstruction_with_explicit_historical_bounds',
        'sealed': True, 'scope': 'Six original TRAIN#5 groups, original P1 synchronization and final BASE/P6 internal#63+#1 evaluation; controlled CURRENT performance diagnostics separated.',
        'original_rows_accounted': len(original), 'diagnostic_rows_separate': len(diagnostic),
        'campaign_observed_UTC_wall': {'first_saved_group1_ROOT_admission_UTC': first,
            'last_original_P6_fresh_reconciled_end_UTC': p6, 'final_evaluation_terminal_UTC': final,
            'group1_to_six_complete_seconds': seconds(first, p6), 'group1_to_final_evaluation_terminal_seconds': seconds(first, final),
            'first_required_serving_reservation_UTC': start_setup, 'last_required_serving_reconciled_end_UTC': final_reservation_end,
            'setup_inclusive_selected_lifecycle_seconds': seconds(start_setup, final_reservation_end),
            'clock_domain': 'timezone-aware UTC wall; no historical full-span monotonic/clock-offset pair',
            'same_original_cycle_boot_ID': '37c9f5d9-3899-4988-9d60-6212b10a184a',
            'active_compute_seconds': None, 'whole_development_campaign_start_or_elapsed': None,
            'limits': 'Enclosing observed lifecycle includes every intervening setup/audit/export/restore/check/wait/parallel diagnostic/failure gap. It does not attribute each gap or establish pure compute duration; initial ROOT CPU work before saved admission and earlier engineering work are outside the anchor.'},
        'training_HTTP_usage_reused': training, 'training_HTTP_total': training_total, 'final_evaluation_HTTP_usage': evaluation,
        'final_evaluation_HTTP_total': eval_total,
        'training_and_final_evaluation_HTTP_total': {k: training_total[k] + eval_total[k] for k in ('HTTP_calls', 'prompt_tokens', 'completion_tokens', 'total_tokens')},
        'all_required_generation_HTTP_counts_exact': True,
        'original_phase_reservations': phase_ledger, 'original_per_card_reservations': per_card,
        'original_reserved_card_hours_bounds': {'lower': sum(original_exact.values()) / 3600, 'upper': sum(original_upper.values()) / 3600,
            'terminal_observation_proxy_not_exact': sum(original_proxy.values()) / 3600},
        'missing_registry_end_bounds': missing_receipts, 'all53_selected_owner_rows': rows,
        'failed_launches_separately_disclosed': failures,
        'original_failed_paired_collector_complete_worker_wall_seconds': None,
        'failed_paired_limits': 'BOOT3A lease wall is reservation/reconciliation time, not a measured collector execute timer. Its saved0/2 episodes are part of the final8 and are never added again to token totals. Overlapping episode walls are not summed as collector elapsed.',
        'controlled_CURRENT_diagnostic_separate': {'baseline_full_charge_seconds': speed['baseline_complete_elapsed_seconds'],
            'candidate_full_charge_seconds': speed['candidate_complete_elapsed_seconds'],
            'known_reserved_card_hours': sum(card_ledger(diagnostic, exact_ends).values()) / 3600,
            'includes_failed_FAST1_reservation': True, 'adds_campaign_optimizer_updates_or_rollouts': False,
            'limits': 'Failed FAST1 and FAST2 prelaunch cost disclosed separately from successful C score. Other optional research/calibration/earlier failed launches are outside this selected registry prefix projection; no goal-wide development compute total is inferred.'},
        'sampled_busy_time_by_phase_or_card': None, 'achieved_occupancy_time': None, 'energy_kWh': None, 'monetary_cost': None,
        'reservation_metric': 'UTC lease bookkeeping intervals: registered start through observed retirement/reconciliation; retirement may lag actual process end. Exact saved endpoints do not establish exact CUDA runtime windows.',
        'busy_limits': 'Reservation interval unions count each card once, including idle resident/wait periods. No complete historical timed busy/occupancy/power trace exists in these receipts; reservation wall is never converted into actual GPU busy time.',
        'closed_audit_gaps': ['Final evaluation prompt/compactor tokens recovered exactly without regeneration.', 'Original lifecycle UTC elapsed anchors recovered.', 'Selected per-phase/card reservation unions recovered with five explicitly bounded historical ends.'],
        'still_unknown': ['Exact five old registry end instants; full historical monotonic clock drift.', 'Busy/occupancy/energy/currency cost and attribution of every lifecycle gap.', 'All earlier engineering, optional diagnostic, warm/capacity token and GPU costs outside the selected required generation ledger.'],
        'agent_raw_HTTP_or_tensor_or_model_payload_reads': False, 'agent_GPU_service_HTTP_lease_actions': 0,
        'source_sha256': {**PINS, str(Path(__file__).resolve()): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}
    assert eval_total == {'HTTP_calls': 189, 'prompt_tokens': 920998, 'completion_tokens': 127067, 'total_tokens': 1048065}
    assert merged_seconds([('2026-10-04T00:00:00+00:00', '2026-10-04T00:00:02+00:00'),
        ('2026-10-04T00:00:01+00:00', '2026-10-04T00:00:03+00:00')]) == 3
    with output.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'output': str(output), 'SHA256': hashlib.sha256(output.read_bytes()).hexdigest(),
        'observed_UTC_wall': value['campaign_observed_UTC_wall'], 'reservation_bounds': value['original_reserved_card_hours_bounds'],
        'HTTP_total': value['training_and_final_evaluation_HTTP_total']}))


if __name__ == '__main__':
    main()
