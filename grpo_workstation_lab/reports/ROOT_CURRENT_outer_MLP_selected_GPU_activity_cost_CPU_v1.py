"""CPU-only outer-MLP sensor ledger; finalized observer AND update proofs required."""
from types import FunctionType
import ROOT_CURRENT_eight_selected_GPU_activity_cost_CPU_v1 as original

globals().update({name: value for name, value in vars(original).items() if not name.startswith('__')})
import ROOT_CURRENT_eight_selected_GPU_activity_cost_CPU_v1 as original
require(sha(original.__file__) == '3d9054147d6b0a14c660efb9b733f6a2683a45d9b0081d8185ba288dec7f3faf',
        'Exact reviewed sensor statistics source required')
ARTIFACT = LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTOUTERMLP1'
ACTIVITY = ARTIFACT / 'ROOT_passive_selected_activity_v1.jsonl'
OBSERVER_CLOSURE = ARTIFACT / 'ROOT_passive_selected_activity_closed_v1.json'
CLOSURE = ARTIFACT / 'root_actual_complete_update_export_v1.json'
ANCHOR = LAB / 'reports/ROOT_actual_CURRENT_outer_MLP_phase_start_anchor_v1.json'
ANCHOR_SHA = 'fd1439cef523fc11146a8a343c3338a82f32c29167d1a8995bdb0194f93e6485'
CONSERVATIVE_START = '2026-10-05T22:44:13.541506+00:00'  # Only an argument to the reused statistics; relabeled below.
OUTPUT = LAB / 'reports/ROOT_CURRENT_outer_MLP_selected_GPU_activity_cost_CPU_v1.json'
MARKDOWN = OUTPUT.with_suffix('.md')
_analyze = FunctionType(original.analyze.__code__, globals(), argdefs=original.analyze.__defaults__)


def validate_observer(row, owner):
    require(row['kind'] == 'ROOT_passive_selected_activity_observer_closed_v1'
            and row['status'] == 'observer_closed' and row['owner'] == owner
            and row['selected_indices'] == list(range(6)) and row['GPU6_observed'] is False
            and row['CUDA_contexts_created'] == row['service_actions'] == 0,
            'Exact closed ROOT observer and selected-card scope required')
    terminal = row['terminal_observation']
    require(terminal['ActiveState'] == 'inactive' and terminal['MainPID'] == '0'
            and terminal['InvocationID'] in ('', owner['invocation_id']),
            'Observer must terminate at the original inactive/Main0 epoch, never a replacement')
    require(row['activity']['path'] == str(ACTIVITY) and type(row['samples']) is int and row['samples'] >= 2,
            'Final exact observer path and sample count required')
    end = row['end']
    require(type(end['time_ns']) is type(end['monotonic_ns']) is int
            and abs(seconds(end['UTC']) - end['time_ns']/1e9) <= .001,
            'Actual final observer UTC/time_ns/monotonic witness required')


def analyze(samples, manifest, owner, closure):
    report = _analyze(samples, manifest, owner, closure)  # Statistics, trapezoids and ranges unchanged.
    report['kind'] = 'ROOT_CURRENT_outer_MLP_selected_GPU_activity_cost_CPU_v1'
    sampling = report['sampling']
    sampling['first_query_seconds_after_captured_before_recipe_start'] = sampling.pop(
        'first_query_seconds_after_conservative_cycle_start')
    report['captured_before_recipe_cycle_start_UTC'] = report.pop('conservative_cycle_start_UTC')
    report.pop('conservative_start_scope')
    report['captured_start_scope'] = 'Exact ROOT before-recipe/admission anchor; parent invocation and update lease start are separate.'
    report['GPU5_display_baseline_note'] = 'GPU5 sampled device power may include its existing display workload/baseline. No subtraction or isolation is claimed.'
    report['complete_cycle_elapsed_seconds'] = None
    report['complete_cycle_elapsed_scope'] = 'Full charged update/export/original fresh cycle belongs to the separate correctness/timing qualifier.'
    return report


def self_check():
    result = original.self_check()  # Exact three reviewed statistics checks.
    owner = {'invocation_id': 'CPU-fixture'}
    row = {'kind': 'ROOT_passive_selected_activity_observer_closed_v1', 'status': 'observer_closed',
        'owner': owner, 'selected_indices': list(range(6)), 'GPU6_observed': False,
        'CUDA_contexts_created': 0, 'service_actions': 0, 'samples': 2,
        'activity': {'path': str(ACTIVITY)}, 'terminal_observation': {'ActiveState': 'inactive', 'MainPID': '0', 'InvocationID': ''},
        'end': {'UTC': '2026-10-05T23:00:00+00:00', 'time_ns': 1791241200000000000, 'monotonic_ns': 1}}
    validate_observer(row, owner)
    for changed in ({'ActiveState': 'active'}, {'MainPID': '1'}, {'InvocationID': 'replacement'}):
        bad = {**row, 'terminal_observation': {**row['terminal_observation'], **changed}}
        try: validate_observer(bad, owner)
        except ValueError: pass
        else: raise AssertionError('Changed/live observer epoch accepted')
    require(ARTIFACT.name == 'RESUMNATIVEK6UPDATECURRENTOUTERMLP1'
            and OUTPUT.stem == 'ROOT_CURRENT_outer_MLP_selected_GPU_activity_cost_CPU_v1'
            and CONSERVATIVE_START == '2026-10-05T22:44:13.541506+00:00', 'Exact outer artifact/anchor/output bindings required')
    return {**result, 'observer_epoch_binding_checks': 'pass', 'new_artifact_anchor_bindings': 'pass'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--self-check', action='store_true')
    parser.add_argument('--observer-closure-sha'); parser.add_argument('--update-closure-sha')
    args = parser.parse_args(argv)
    if args.self_check: return self_check()
    if not args.execute:
        return {'status': 'CPU_staging_only_wait_closed_observer_AND_natural_update_proof', 'runtime_actions': 0,
            'growing_activity_file_read_or_hashed': False, 'final_reports_created': False,
            'required_future_flags': ['--execute', '--observer-closure-sha', '--update-closure-sha']}
    require(args.observer_closure_sha and args.update_closure_sha, 'Both actual final closure SHAs required before activity access')
    require(sha(OBSERVER_CLOSURE) == args.observer_closure_sha and sha(CLOSURE) == args.update_closure_sha,
            'Only exact sealed observer/update closure files admitted')
    require(sha(ANCHOR) == ANCHOR_SHA, 'Exact captured before-recipe clock anchor changed')
    manifest = load(ARTIFACT / 'manifest.json'); owner = load(ARTIFACT / 'parent_owned_v1.json')
    observer = load(OBSERVER_CLOSURE); closure = load(CLOSURE); anchor = load(ANCHOR)
    validate_observer(observer, owner)
    require(closure['status'] == 'pass' and closure['phase'] == 'update_export_only_before_fresh'
            and closure['original_worker_epoch_gone'] is closure['selected_GPU_apps_absent'] is True
            and closure['campaign_counter_mutations'] == 0, 'Original passed natural update closure required BEFORE activity access')
    require(anchor['kind'] == 'ROOT_actual_CURRENT_outer_MLP_pre_recipe_charged_clock_anchor_v1'
            and anchor['UTC'] == CONSERVATIVE_START, 'Actual exact pre-recipe anchor required')
    require(sha(ACTIVITY) == observer['activity']['sha256'], 'ROOT-finalized flush/fsync activity hash differs')
    samples = parse_samples(ACTIVITY.read_text().splitlines(), manifest, owner)
    require(len(samples) == observer['samples']
            and samples[-1]['after']['monotonic_ns'] <= observer['end']['monotonic_ns'], 'Final observer sample count/end differs')
    require(seconds(samples[0]['before']['UTC']) >= seconds(closure['ended_lease']['started_utc'])
            and seconds(samples[-1]['after']['UTC']) <= seconds(closure['ended_lease']['ended_utc']),
            'Selected sensor samples must remain within this update reservation; no fresh-cycle samples admitted')
    report = analyze(samples, manifest, owner, closure)
    report.update(activity_finalized_by_ROOT_typed_observer_closure=True, observer_process_not_queried=True,
        inputs={'activity': link(ACTIVITY), 'observer_closure': link(OBSERVER_CLOSURE), 'update_closure': link(CLOSURE),
            'captured_before_recipe_anchor': link(ANCHOR), 'manifest': link(ARTIFACT / 'manifest.json'),
            'owner': link(ARTIFACT / 'parent_owned_v1.json'), 'reader_source': link(Path(__file__)),
            'reused_statistics_source': link(Path(original.__file__))})
    lines = ['# CURRENT outer-MLP selected GPU activity and cost', '',
        'Final saved sensor samples only. Registered update reservation, sampled sensor energy and complete-cycle elapsed are separate.', '',
        '| GPU type | Cards | Registered update card-hours | Approximate sampled device energy (kWh) |', '|---|---:|---:|---:|']
    for kind, row in report['GPU_type_totals'].items():
        lines.append(f"| {kind} | {row['card_count']} | {row['exact_registered_reservation_card_hours']:.8f} | {row['approximate_sampled_sensor_energy_kWh']:.6f} |")
    sampling = report['sampling']
    lines += ['', f"Samples: {len(samples)}; midpoint integration span: {sampling['observed_midpoint_interval_seconds']:.3f}s.",
        f"Sampling starts {sampling['first_query_seconds_after_registered_lease_start']:.3f}s after the registered update lease and {sampling['first_query_seconds_after_captured_before_recipe_start']:.3f}s after the exact pre-recipe anchor ({CONSERVATIVE_START}). Startup/tail energy is not extrapolated.", '',
        report['sensor_energy_semantics'], '', report['GPU5_display_baseline_note'], '', report['GPU_activity_semantics'], '', report['memory_semantics'], '',
        'Per-rank backward durations are saved metadata. No timestamped backward start is inferred or sensor sample assigned to that phase. Card-hours cover only this update lease; fresh/whole-cycle elapsed belongs to the separate qualifier.', '',
        f"[Exact JSON ledger]({OUTPUT})"]
    require(not OUTPUT.exists() and not MARKDOWN.exists(), 'Create-only final output paths required')
    with OUTPUT.open('x') as handle: json.dump(report, handle, sort_keys=True, indent=2); handle.write('\n')
    with MARKDOWN.open('x') as handle: handle.write('\n'.join(lines) + '\n')
    return {'status': report['status'], 'report': link(OUTPUT), 'markdown': link(MARKDOWN), 'GPU_actions': 0, 'payload_reads': 0}


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True))
