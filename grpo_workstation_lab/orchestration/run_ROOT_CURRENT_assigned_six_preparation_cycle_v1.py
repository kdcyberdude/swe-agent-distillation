"""ROOT exact-once update, original fresh restore, and saved-baseline comparison."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import run_ROOT_CURRENT_update_fresh_controlled_arm_v1 as common

LAB = common.L
UPDATE = 'RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP1'
FRESH = 'RESUMNATIVEK6RESTOREV6CURRENTASSIGNEDSIXPREP1'


def command(argv, output):
    with contextlib.redirect_stdout(io.StringIO()):
        result = common.command_once(argv, output)
    print(json.dumps({'event': 'assigned_six_phase_complete', 'execution': common.link(output)}), flush=True)
    return result


def execute(path, digest):
    common.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'ROOT controller must hide CUDA')
    ref = {'path': str(path.resolve()), 'sha256': digest}
    control = common.checked(ref)
    common.require(control['kind'] == 'ROOT_CURRENT_assigned_six_preparation_exact_once_controller_v1'
        and control['controller_source'] == common.link(Path(__file__))
        and control['unchanged_wait_command_source'] == common.link(Path(common.__file__)),
        'Exact ROOT controller and unchanged natural-wait helper required')
    packet, peer, component, prior, start = (common.checked(control[key]) for key in
        ('source_packet', 'independent_review', 'actual_component', 'preceding_qualification', 'charged_start_anchor'))
    common.require(packet['CPU_checks_status'] == 'pass' and packet['GPU_runtime_actions'] == 0
        and peer['independent_review'] is True and peer['status'] == 'pass_CPU_source_scope_only'
        and peer['reviewed_packet'] == control['source_packet']
        and peer['source_sha256'] == packet['source_sha256']
        and component['status'] == prior['status'] == 'pass' and component['lease']['ended'] is True
        and prior['actual_CURRENT_P4_group5_cycle_correctness_qualified'] is True,
        'Exact CPU source review and actual closed predecessor/component required')
    recipe = common.checked(control['runtime_recipe'])
    descriptor = recipe['assigned_preparation']
    common.require(descriptor['source_packet'] == control['source_packet']
        and descriptor['independent_review'] == control['independent_review']
        and Path(control['runtime_recipe']['path']).stat().st_mtime_ns >= start['time_ns']
        and start['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'Reviewed recipe must be published after the charged start anchor')
    update, fresh = (LAB / 'experiments' / name for name in (UPDATE, FRESH))
    common.require(not update.exists() and not fresh.exists(), 'Both exact-once namespaces must be unused')
    plan = control['argv']
    common.require(plan['update'][plan['update'].index('--id') + 1] == UPDATE
        and plan['fresh'][plan['fresh'].index('--id') + 1] == FRESH
        and plan['update'][plan['update'].index('--runtime-manifest') + 1] == control['runtime_recipe']['path']
        and not any('ROOT_FILL_' in arg for values in plan.values() for arg in values),
        'Resolved exact update and original-fresh arguments required')
    launch = command(plan['update'], LAB / 'reports/ROOT_actual_CURRENT_assigned_six_parent_launch_execution_v1.json')
    owner = json.loads((update / 'parent_owned_v1.json').read_text())
    common.require(launch['result']['original_owner'] == owner, 'Actual original update owner required')
    actual = update / 'ROOT_actual_update_launch_execution_v1.json'
    common.create(actual, {**launch, 'actual_launch': launch['result'], 'start_UTC': start['UTC'],
        'start_monotonic_ns': start['monotonic_ns'], 'phase_start_clock_anchor': start,
        'phase_end_clock_anchor': launch['end'], 'timing_is_upper_bound_interval': False})
    common.wait_natural(owner)
    closed = command(plan['update_closure'], update / 'ROOT_actual_update_natural_closure_execution_v1.json')
    restored = command(plan['fresh'], update / 'ROOT_actual_original_factory_fresh_launch_execution_v1.json')
    fresh_owner = json.loads((fresh / 'parent_owned_v1.json').read_text())
    common.require(restored['result']['original_owner'] == fresh_owner, 'Actual original fresh owner required')
    common.wait_natural(fresh_owner)
    restored_closed = command(plan['fresh_closure'], fresh / 'ROOT_actual_original_factory_fresh_closure_execution_v1.json')
    end = common.anchor()
    complete = update / 'ROOT_actual_update_export_original_factory_fresh_complete_v1.json'
    common.create(complete, {'kind': 'ROOT_actual_CURRENT_matched_arm_complete_v1', 'status': 'pass', 'arm': 'candidate',
        'control': ref, 'update_manifest': common.link(update / 'manifest.json'), 'update_owner': common.link(update / 'parent_owned_v1.json'),
        'actual_update_launch_execution': common.link(actual), 'update_closure': closed['result']['proof'],
        'fresh_closure': restored_closed['result']['proof'], 'end_UTC': end['UTC'], 'phase_end_clock_anchor': end,
        'all_GPU_phases_complete': True, 'new_rollouts': 0, 'campaign_counter_mutations': 0, 'optimizer_update_diagnostic_only': 1})
    inputs = {**prior['inputs'], 'candidate': {'arm_complete': common.link(complete)},
        'new_execution_source_packet': control['source_packet'], 'new_execution_independent_review': control['independent_review']}
    inputs_path = LAB / 'reports/ROOT_actual_native_CURRENT_assigned_six_preparation_closed_inputs_v1.json'
    common.create(inputs_path, inputs)
    reader = list(plan['reader'])
    reader[reader.index('--inputs') + 1] = str(inputs_path)
    reader[reader.index('--inputs-sha') + 1] = common.sha(inputs_path)
    command(reader, LAB / 'reports/ROOT_actual_native_CURRENT_assigned_six_preparation_verification_execution_v1.json')
    print(json.dumps({'event': 'actual_assigned_six_complete_cycle_verified'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--control', type=Path); parser.add_argument('--control-sha')
    args = parser.parse_args()
    if args.execute:
        common.require(args.control is not None and args.control_sha, 'Exact ROOT control required')
        execute(args.control, args.control_sha)
    else:
        print(json.dumps({'status': 'CPU_dry_no_actions', 'GPU_actions': 0, 'service_actions': 0}))
