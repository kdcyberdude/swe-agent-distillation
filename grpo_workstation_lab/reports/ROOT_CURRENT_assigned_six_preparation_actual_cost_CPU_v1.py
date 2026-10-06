"""Saved ID2 costs only; exact closed update, fresh, and observer proofs required."""
from types import FunctionType
import ROOT_CURRENT_connections_outer_MLP_selected_GPU_activity_cost_CPU_v1 as __prior

globals().update({name: value for name, value in vars(__prior).items() if not name.startswith('__')})
require(sha(__prior.__file__) == '814ac8a978af9c4dda006b71873257d69cc13aca85fd0348053e22dd85503107',
        'Exact reviewed saved-sensor statistics source required')
ARTIFACT = LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP2'
ACTIVITY = ARTIFACT / 'ROOT_passive_selected_activity_v1.jsonl'
OBSERVER_CLOSURE = ARTIFACT / 'ROOT_passive_selected_activity_closed_v1.json'
CLOSURE = ARTIFACT / 'root_actual_complete_update_export_v1.json'
OUTPUT = LAB / 'reports/ROOT_CURRENT_assigned_six_preparation_actual_cost_CPU_v1.json'
MARKDOWN = OUTPUT.with_suffix('.md')
FAILED = {'path': str(LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP1/ROOT_actual_failed_before_preparation_closed_v1.json'),
          'sha256': 'd45812c36439c547ea232c8c28f684113b1b73e37afcd01fc7beba0acccf5da2'}
PREVIOUS = {'path': str(LAB / 'reports/ROOT_actual_native_CURRENT_connections_outer_MLP_cycle_qualification_v1.json'),
            'sha256': '72e819731a496ac9b35e0b4e8b1ec29f767aa84864e6b64bb2df3faddca2359b'}


def _bind(function):
    value = FunctionType(function.__code__, globals(), function.__name__, function.__defaults__, function.__closure__)
    value.__kwdefaults__ = function.__kwdefaults__
    return value


# Exact statistical code and original sensor/epoch predicates; only ID2 globals change.
_analyze = _bind(__prior._analyze)
validate_observer = _bind(__prior.validate_observer)
analyze = _bind(__prior.analyze)


def checked(ref):
    path = Path(ref['path'])
    require(path.is_relative_to(LAB) and path.suffix == '.json' and sha(path) == ref['sha256'],
            'Only exact saved small JSON proof references admitted')
    return load(path)


def stamp(row):
    require(type(row['time_ns']) is type(row['monotonic_ns']) is int
            and abs(seconds(row['UTC']) - row['time_ns'] / 1e9) <= .001, 'Actual paired phase clock required')
    return row['monotonic_ns'] / 1e9


def span(left, right):
    elapsed = stamp(right) - stamp(left)
    require(elapsed >= 0 and abs((seconds(right['UTC']) - seconds(left['UTC'])) - elapsed) <= .25,
            'Ordered same-boot phase clocks with bounded saved offset drift required')
    return {'start': left, 'end': right, 'elapsed_monotonic_seconds': elapsed}


def union_seconds(intervals):
    merged = []
    for left, right in sorted(intervals):
        require(right > left, 'Positive measured lease bookkeeping interval required')
        if merged and left <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], right)
        else: merged.append([left, right])
    return sum(right - left for left, right in merged)


def phase_sensor_energy(samples, left, right):
    # Keep only original adjacent pairs entirely inside this phase. No interpolation
    # to a boundary, joining across missing data, or startup/tail extrapolation.
    totals = {}
    for index in TYPE:
        joules = covered = 0.; pairs = 0
        for a, b in zip(samples, samples[1:]):
            if not left <= a['midpoint_monotonic_seconds'] < b['midpoint_monotonic_seconds'] <= right: continue
            points = [{'time': row['midpoint_monotonic_seconds'], 'value': row['cards'][index]} for row in (a, b)]
            value = summary(points, 'power_W')
            joules += value['integral_value_seconds']; covered += value['covered_pair_seconds']; pairs += value['covered_pairs']
        totals[str(index)] = {'approximate_sampled_device_energy_J': joules,
            'covered_adjacent_pair_seconds': covered, 'covered_pairs': pairs}
    return {'per_card': totals, 'phase_seconds': right - left,
            'boundary_crossing_pairs_omitted': True, 'missing_or_unsampled_energy_extrapolated': False}


def startup_metadata(manifest, owner, closure, samples):
    witness = closure['assigned_preparation_closed']
    ready, post, release = (checked(witness[key]) for key in ('READY', 'post_seal', 'release'))
    require(witness['all6_writer_epochs_gone'] is witness['all_parent_readers_and_FDs_released'] is True
            and ready['post_seal'] == witness['post_seal'] and ready['writers'] == post['writers'] == witness['writers']
            and len(ready['writers']) == 6 and len(post['tensor_sha256']) == len(post['descriptors']) == 890
            and ready['all_four_seals'] is post['all_four_seals'] is post['all_writers_exited'] is post['post_seal_hashes_exact'] is True,
            'Only source-qualified actual sealed890 and six naturally exited writers admitted')
    for row in (ready, post):
        require(row['owner'] == owner and row['manifest_sha256'] == closure['manifest']['sha256']
                and row['source_sha256'] == manifest['source_sha256'], 'Exact ID2 startup source/owner proof required')
    require(release['owner'] == owner and release['assigned_preparation'] == manifest['assigned_preparation']
            and release['all_parent_readers_and_FDs_released'] is release['owned_children_gone'] is True,
            'Actual same backing owner release required')
    cost_path = ARTIFACT / 'assigned_six_preparation_cost_v1.json'; cost = load(cost_path)
    require(cost['kind'] == 'native_CURRENT_assigned_six_preparation_cost_v1' and cost['owner'] == owner
            and cost['manifest_sha256'] == closure['manifest']['sha256'] and cost['sampled_not_continuous_card_peak'] is True,
            'Exact saved preparation clock/sample ledger required')
    writers = []; starts = []; ends = []
    for rank, ref in enumerate(ready['writers']):
        row = checked(ref); clocks = row['clocks']
        require(row['status'] == 'pass' and row['owner'] == owner and row['rank'] == row['physical_index'] == rank
                and row['GPU_uuid'] == manifest['resource_request']['gpu_uuids'][rank]
                and row['manifest_sha256'] == closure['manifest']['sha256']
                and row['both_branches_joined'] is row['writable_aliases_released'] is row['mappings_closed'] is True,
                'Actual corresponding fixed-six writer rows required')
        dense = span(clocks['dense_start'], clocks['dense_end']); packed = span(clocks['packed_start'], clocks['packed_end'])
        overall = span(clocks['overall_start'], clocks['overall_end']); span(clocks['closed'], clocks['overall_end'])
        require(stamp(clocks['overall_start']) <= min(stamp(clocks['dense_start']), stamp(clocks['packed_start']))
                and max(stamp(clocks['dense_end']), stamp(clocks['packed_end'])) <= stamp(clocks['closed']),
                'Both preparation branches must lie inside writer lifetime and close after joining')
        starts.append(clocks['overall_start']); ends.append(clocks['overall_end'])
        overlap = max(0., min(stamp(clocks['dense_end']), stamp(clocks['packed_end']))
            - max(stamp(clocks['dense_start']), stamp(clocks['packed_start'])))
        writers.append({'rank': rank, 'GPU_type': TYPE[rank], 'overall': overall, 'CPU_dense_branch': dense,
            'GPU_packed_branch_wall': packed, 'branch_overlap_seconds': overlap,
            'branch_wall_is_not_GPU_busy_time': True, 'copy_hash_timings': row['copy_hash_timings'],
            'Torch_peak_allocated_bytes': row['torch_peak_allocated_device_bytes'],
            'Torch_peak_reserved_bytes': row['torch_peak_reserved_device_bytes']})
    first, last = min(starts, key=stamp), max(ends, key=stamp)
    phases = {'parent_start_to_first_writer': span(cost['start'], first),
        'six_writer_enclosing_wall': span(first, last),
        'last_writer_to_sealed_hash_complete': span(last, cost['sealed_hash_complete']),
        'all_preparation_before_READY': span(cost['start'], cost['sealed_hash_complete']),
        'hash_complete_through_training_export_reader_release': span(cost['sealed_hash_complete'], release['end'])}
    for name in ('parent_start_to_first_writer', 'six_writer_enclosing_wall', 'last_writer_to_sealed_hash_complete'):
        phase = phases[name]; phase['sampled_energy'] = phase_sensor_energy(samples, stamp(phase['start']), stamp(phase['end']))
    memory = cost['card_memory_samples']
    return {'inputs': {'cost': link(cost_path), **witness}, 'phases': phases, 'writers': writers,
        'pure_join_seal_or_POSTSEAL_hash_duration': None,
        'missing_clock_boundaries': 'No independent join/seal/hash-start or learner/backward-start clocks; last-writer-to-hash includes waits, checks, seals and hash. No mtime inference.',
        'startup_sampled_card_memory_used_peak_bytes': {str(i): max(row['card_used_bytes'][str(i)] for row in memory) for i in TYPE},
        'startup_owned_host_memory': cost['owned_host_memory'], 'sampled_memory_count': len(memory),
        'card_memory_highwater_is_sampled_not_continuous': True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--self-check', action='store_true')
    parser.add_argument('--observer-closure-sha'); parser.add_argument('--update-closure-sha')
    parser.add_argument('--qualification'); parser.add_argument('--qualification-sha')
    args = parser.parse_args(argv)
    if args.self_check:
        require(union_seconds([(0, 10), (8, 12), (20, 22)]) == 14, 'Overlapping retirement intervals double-counted')
        point = lambda t, power: {'midpoint_monotonic_seconds': t, 'cards': {i: {'power_W': power} for i in TYPE}}
        row = phase_sensor_energy([point(0, 100), point(5, 200), point(10, 300)], 2, 9)
        require(all(v['covered_pairs'] == 0 for v in row['per_card'].values()), 'Boundary crossing pairs gained invented energy')
        row = phase_sensor_energy([point(0, 100), point(5, 200), point(10, None)], 0, 10)
        require(all(v['covered_adjacent_pair_seconds'] == 5 and v['approximate_sampled_device_energy_J'] == 750
                    for v in row['per_card'].values()), 'Missing samples gained energy or coverage')
        return {'CPU_checks_status': 'pass', 'new_checks': 3, 'GPU_actions': 0, 'live_reads': 0, 'future_artifact_reads': 0}
    if not args.execute:
        return {'status': 'CPU_staging_wait_exact_closed_ID2_cycle_and_observer', 'GPU_actions': 0,
                'growing_activity_read_or_hashed': False, 'final_reports_created': False}
    require(all((args.observer_closure_sha, args.update_closure_sha, args.qualification, args.qualification_sha)),
            'Actual closed observer/update/full-cycle qualification refs required before activity access')
    qualification_ref = {'path': args.qualification, 'sha256': args.qualification_sha}; qualified = checked(qualification_ref)
    require(qualified['kind'] == 'ROOT_actual_native_CURRENT_assigned_six_preparation_cycle_qualification_v2'
            and qualified['status'] == 'pass' and qualified['actual_CURRENT_P4_group5_cycle_correctness_qualified'] is True,
            'Actual closed ID2 original CURRENT raw/state/fresh qualification required')
    complete = checked(qualified['inputs']['candidate']['arm_complete']); closure = checked(complete['update_closure'])
    require(complete['kind'] == 'ROOT_actual_CURRENT_matched_arm_complete_v1' and complete['status'] == 'pass'
            and complete['all_GPU_phases_complete'] is True and complete['update_closure'] == {'path': str(CLOSURE), 'sha256': args.update_closure_sha},
            'Actual natural update plus original fresh complete proof required')
    manifest, owner = checked(closure['manifest']), checked(closure['owner']); fresh = checked(complete['fresh_closure'])
    require(manifest['id'] == ARTIFACT.name and manifest['resource_request']['physical_gpu_indices'] == list(TYPE)
            and fresh['status'] == 'pass' and fresh['optimizer_steps'] == 0 and fresh['restored_updates_completed'] == 5
            and fresh['sequence_tokens'] == 1597 and fresh['action_tokens'] == 295
            and fresh['original_worker_epochs_gone'] is fresh['selected_GPU_apps_absent'] is True,
            'Only exact ID2 update and all-six original-factory zeroStep fresh admitted')
    observer = checked({'path': str(OBSERVER_CLOSURE), 'sha256': args.observer_closure_sha}); validate_observer(observer, owner)
    require(sha(ACTIVITY) == observer['activity']['sha256'], 'ROOT closed final activity hash required')
    samples = parse_samples(ACTIVITY.read_text().splitlines(), manifest, owner)
    require(len(samples) == observer['samples'] and samples[-1]['after']['monotonic_ns'] <= observer['end']['monotonic_ns']
            and seconds(samples[0]['before']['UTC']) >= seconds(closure['ended_lease']['started_utc'])
            and seconds(samples[-1]['after']['UTC']) <= seconds(closure['ended_lease']['ended_utc']), 'Final samples must lie inside the exact update reservation')
    global CONSERVATIVE_START
    timing = qualified['timings']['candidate']; CONSERVATIVE_START = timing['controller_start_UTC']
    elapsed = seconds(complete['end_UTC']) - seconds(CONSERVATIVE_START)
    require(abs(elapsed - qualified['candidate_complete_elapsed_seconds']) < 1e-5 and elapsed > 0,
            'Complete original retained charged wall-clock differs')
    report = analyze(samples, manifest, owner, closure); failed = checked(FAILED); prior = checked(PREVIOUS)
    leases = [closure['ended_lease'], fresh['ended_lease'], failed['ended_lease']]
    expected_ids = [ARTIFACT.name, 'RESUMNATIVEK6RESTOREV6CURRENTASSIGNEDSIXPREP2', 'RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP1']
    for lease, identity in zip(leases, expected_ids):
        require(lease['id'] == identity and lease['ended'] is True and lease['state_at_launch'] == 'ended'
                and lease['gpu_uuids'] == manifest['resource_request']['gpu_uuids'], 'Same six-card exact ended bookkeeping leases required')
    require(failed['status'] == 'failed' and failed['GPU6_touched'] is False, 'Preserved failed ID1 overhead proof required')
    intervals = [(seconds(v['started_utc']), seconds(v['ended_utc'])) for v in leases]; reserved = union_seconds(intervals)
    require(all(seconds(CONSERVATIVE_START) <= left < right <= seconds(complete['end_UTC']) for left, right in intervals),
            'Every counted failed/update/fresh reservation must lie within the retained charged cycle')
    report.update(kind=OUTPUT.stem, complete_cycle_elapsed_seconds=elapsed,
        complete_cycle_elapsed_scope='Retained ROOT pre-recipe start through fresh closure serialization; includes failed ID1, repair gap and independent VRAM calibration detour. Conservative charged wall, not intrinsic startup/train-only time.',
        complete_charged_six_card_wall_proxy_seconds=6 * elapsed, complete_charged_six_card_wall_proxy_hours=6 * elapsed / 3600,
        registered_lease_bookkeeping={'leases': leases, 'per_card_union_seconds': reserved, 'all6_union_card_hours': 6 * reserved / 3600,
            'type_union_card_hours': {kind: sum(v == kind for v in TYPE.values()) * reserved / 3600 for kind in set(TYPE.values())},
            'scope': 'ID1 failed update + ID2 update + own original fresh only; retirement may lag actual process end. Separate calibration reservation excluded; no fabricated busy time.'},
        preparation=startup_metadata(manifest, owner, closure, samples),
        comparison={'previous_closed_all32_mixed_outer_cycle': PREVIOUS,
            'previous_complete_elapsed_seconds': prior['candidate_complete_elapsed_seconds'],
            'original_saved_BASE_complete_elapsed_seconds': qualified['baseline_complete_elapsed_seconds'],
            'new_complete_elapsed_seconds': elapsed,
            'causal_startup_speedup_claimed': False,
            'limitations': 'Preceding full cycle and this cycle have distinct repair/calibration overhead; elapsed comparison alone does not isolate startup scheduling.'},
        inputs={'qualification': qualification_ref, 'complete': qualified['inputs']['candidate']['arm_complete'],
            'observer_closure': link(OBSERVER_CLOSURE), 'activity': link(ACTIVITY), 'update_closure': complete['update_closure'],
            'fresh_closure': complete['fresh_closure'], 'failed_attempt': FAILED, 'reader_source': link(Path(__file__)),
            'reused_statistics_source': link(Path(__prior.__file__))},
        energy_scope='Finalized selected-device samples in successful ID2 update only; no failed ID1, calibration, fresh or whole-host energy extrapolation.',
        device_busy_time_measured=False, physical_minimum_claimed=False)
    lines = ['# CURRENT six-writer startup: actual saved costs', '',
        f"Fully charged update/export/fresh cycle: {elapsed:.3f}s ({6 * elapsed / 3600:.6f} six-card wall-hours proxy).",
        f"Ended-lease bookkeeping union including failed ID1: {6 * reserved / 3600:.6f} card-hours; separate calibration reservation excluded.", '',
        f"Sampled ID2 update device energy: {report['aggregate_approximate_sampled_sensor_energy_kWh']:.6f} kWh; no startup/tail/fresh extrapolation.", '',
        '| Startup interval | Measured wall seconds |', '|---|---:|']
    for name, value in report['preparation']['phases'].items(): lines.append(f"| {name} | {value['elapsed_monotonic_seconds']:.3f} |")
    lines += ['', report['complete_cycle_elapsed_scope'], '', report['preparation']['missing_clock_boundaries'], '',
        report['sensor_energy_semantics'], '', report['GPU_activity_semantics'], '', report['GPU5_display_baseline_note'], '',
        'All six writer branch clocks, memory peaks, sensor coverage and exact proof links are in the JSON. Packed branch wall is not measured GPU busy time. No causal startup-only speedup or physical optimum claim.', '', f'[Exact JSON ledger]({OUTPUT})']
    require(not OUTPUT.exists() and not MARKDOWN.exists(), 'Create-only final cost outputs required')
    with OUTPUT.open('x') as handle: json.dump(report, handle, indent=2, sort_keys=True); handle.write('\n')
    with MARKDOWN.open('x') as handle: handle.write('\n'.join(lines) + '\n')
    return {'status': report['status'], 'report': link(OUTPUT), 'markdown': link(MARKDOWN), 'GPU_actions': 0, 'payload_reads': 0}


if __name__ == '__main__': print(json.dumps(main(), sort_keys=True))
