"""ROOT exact-once mixed connections cycle after actual component closure."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path

import run_ROOT_CURRENT_update_fresh_controlled_arm_v1 as common

LAB = common.L
UPDATE = 'RESUMNATIVEK6UPDATECURRENTCONNECTIONSOUTERMLP1'
FRESH = 'RESUMNATIVEK6RESTOREV6CURRENTCONNECTIONSOUTERMLP1'
CONFIGURATION = {'stream_count_by_physical_rank': [32] * 6,
                 'compute_connections_by_physical_rank': [8, 8, 32, 32, 32, 8],
                 'copy_connections_by_physical_rank': [8] * 6}


def command(argv, output):
    with contextlib.redirect_stdout(io.StringIO()):
        result = common.command_once(argv, output)
    print(json.dumps({'event': 'mixed_cycle_phase_complete', 'execution': common.link(output)}), flush=True)
    return result


def execute(control_path, control_sha):
    common.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'ROOT controller must hide CUDA')
    control_ref = {'path': str(control_path.resolve()), 'sha256': control_sha}
    control = common.checked(control_ref)
    common.require(control['kind'] == 'ROOT_CURRENT_connections_outer_MLP_exact_once_controller_v1'
                   and control['controller_source'] == common.link(Path(__file__))
                   and control['unchanged_wait_command_source'] == common.link(Path(common.__file__))
                   and control['ROOT_selected_configuration'] == CONFIGURATION,
                   'Exact ROOT source, helper and selected configuration required')
    packet, peer, plan, prior, mixed = (common.checked(control[key]) for key in
        ('source_packet', 'independent_review', 'corrected_argv_plan', 'actual_outer_qualification', 'actual_mixed_component'))
    common.require(packet['kind'] == 'native_CURRENT_connections_outer_MLP_v1_CPU_candidate'
                   and packet['CPU_checks_status'] == 'pass' and packet['GPU_runtime_actions'] == 0
                   and peer['status'] == 'pass_CPU_source_scope_only' and peer['independent_review'] is True
                   and peer['reviewed_packet'] == control['source_packet']
                   and peer['source_sha256'] == packet['source_sha256'], 'Exact new source packet and peer required')
    common.require(prior['status'] == 'pass' and prior['actual_CURRENT_P4_group5_cycle_correctness_qualified'] is True
                   and mixed['status'] == 'pass' and mixed['lease']['ended'] is True,
                   'Actual passed full predecessor and naturally closed mixed component required')
    common.require(control['actual_mixed_component']['path'] == str(
        LAB / 'experiments/V8MIXEDCONNECTIONSSIXASYNCV1/root_actual_component_closed_v1.json'), 'Exact mixed component required')
    recipe, start = (common.checked(control[key]) for key in ('runtime_recipe', 'charged_start_anchor'))
    descriptor = recipe['connections_execution']
    common.require(descriptor['configuration'] == CONFIGURATION
                   and descriptor['source_packet'] == control['source_packet']
                   and descriptor['independent_review'] == control['independent_review']
                   and descriptor['actual_predecessor_full_cycle'] == control['actual_outer_qualification']
                   and descriptor['actual_mixed_component'] == control['actual_mixed_component'], 'Exact runtime descriptor required')
    common.require(start['kind'] == 'ROOT_actual_CURRENT_connections_outer_MLP_pre_recipe_charged_clock_anchor_v1'
                   and start['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
                   and start['time_ns'] >= mixed['time_ns']
                   and Path(control['runtime_recipe']['path']).stat().st_mtime_ns >= start['time_ns'],
                   'New ROOT post-component clock must precede recipe publication')
    update, fresh = (LAB / 'experiments' / name for name in (UPDATE, FRESH))
    common.require(not update.exists() and not fresh.exists(), 'Both exact-once namespaces must be unused')
    update_argv, fresh_argv = plan['update_argv'], plan['original_fresh_argv']
    common.require(update_argv[update_argv.index('--id') + 1] == UPDATE
                   and fresh_argv[fresh_argv.index('--id') + 1] == FRESH
                   and update_argv[update_argv.index('--runtime-manifest') + 1] == control['runtime_recipe']['path']
                   and fresh_argv[fresh_argv.index('--V6-review') + 1] == str(
                       LAB / 'reports/PP1_three_actor_K6_v1_independent_source_review.json')
                   and fresh_argv[fresh_argv.index('--V6-review-sha') + 1] ==
                       '7156f7c4889b629d4aacba15151bd4d0a6f68c40500a10871aace3b0ee3ddbb2'
                   and not any('ROOT_FILL_' in value for value in (*update_argv, *fresh_argv)),
                   'Exact resolved update/fresh argv and original actor review required')
    launch = command(update_argv, LAB / 'reports/ROOT_actual_CURRENT_connections_outer_MLP_parent_launch_execution_v1.json')
    owner = json.loads((update / 'parent_owned_v1.json').read_text())
    common.require(launch['result']['original_owner'] == owner, 'Exact original update owner required')
    actual_path = update / 'ROOT_actual_update_launch_execution_v1.json'
    common.create(actual_path, {**launch, 'actual_launch': launch['result'], 'start_UTC': start['UTC'],
        'start_monotonic_ns': start['monotonic_ns'], 'phase_start_clock_anchor': start,
        'phase_end_clock_anchor': launch['end'], 'actual_parent_invocation_start_UTC': launch['start']['UTC'],
        'actual_parent_invocation_start_monotonic_ns': launch['start']['monotonic_ns'],
        'charged_interval_start_scope': start['scope'], 'exact_candidate_parent_duration_claimed': False,
        'timing_is_upper_bound_interval': False})
    common.wait_natural(owner)
    command(plan['update_natural_closure_argv'], update / 'ROOT_actual_update_natural_closure_execution_v1.json')
    restored = command(fresh_argv, update / 'ROOT_actual_original_factory_fresh_launch_execution_v1.json')
    fresh_owner = json.loads((fresh / 'parent_owned_v1.json').read_text())
    common.require(restored['result']['original_owner'] == fresh_owner, 'Exact original fresh owner required')
    common.wait_natural(fresh_owner)
    closure = command(plan['original_fresh_natural_closure_argv'], fresh / 'ROOT_actual_original_factory_fresh_closure_execution_v1.json')
    end = common.anchor()
    complete = update / 'ROOT_actual_update_export_original_factory_fresh_complete_v1.json'
    common.create(complete, {'kind': 'ROOT_actual_CURRENT_matched_arm_complete_v1', 'status': 'pass', 'arm': 'candidate',
        'control': control_ref, 'update_manifest': common.link(update / 'manifest.json'),
        'update_owner': common.link(update / 'parent_owned_v1.json'), 'actual_update_launch_execution': common.link(actual_path),
        'update_closure': common.link(update / 'root_actual_complete_update_export_v1.json'), 'fresh_closure': closure['result']['proof'],
        'end_UTC': end['UTC'], 'phase_end_clock_anchor': end, 'all_GPU_phases_complete': True,
        'new_rollouts': 0, 'campaign_counter_mutations': 0, 'optimizer_update_diagnostic_only': 1})
    inputs = {**prior['inputs'], 'candidate': {'arm_complete': common.link(complete)},
              'new_execution_source_packet': control['source_packet'], 'new_execution_independent_review': control['independent_review']}
    inputs_path = LAB / 'reports/ROOT_actual_native_CURRENT_connections_outer_MLP_closed_inputs_v1.json'
    common.create(inputs_path, inputs)
    output = LAB / 'reports/ROOT_actual_native_CURRENT_connections_outer_MLP_cycle_qualification_v1.json'
    reader = [*plan['reader_argv_after_ROOT_seals_inputs']]
    reader[reader.index('--inputs') + 1] = str(inputs_path)
    reader[reader.index('--inputs-sha') + 1] = common.sha(inputs_path)
    common.require(reader[reader.index('--output') + 1] == str(output), 'Exact new full-cycle output required')
    command(reader, LAB / 'reports/ROOT_actual_native_CURRENT_connections_outer_MLP_verification_execution_v1.json')
    print(json.dumps({'event': 'actual_connections_outer_MLP_cycle_verified', 'proof': common.link(output)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--control', type=Path); parser.add_argument('--control-sha')
    args = parser.parse_args()
    if args.execute:
        common.require(args.control is not None and args.control_sha, 'Exact typed ROOT control required')
        execute(args.control, args.control_sha)
    else:
        print(json.dumps({'status': 'CPU_dry_no_actions', 'GPU_actions': 0, 'service_actions': 0}))


if __name__ == '__main__':
    main()
