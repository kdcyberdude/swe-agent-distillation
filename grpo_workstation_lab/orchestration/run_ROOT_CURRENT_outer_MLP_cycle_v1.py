"""ROOT exact-once update, natural closure, original fresh restore and CPU comparison."""
import argparse
import json
import os
from pathlib import Path

import run_ROOT_CURRENT_update_fresh_controlled_arm_v1 as common

LAB = common.L
UPDATE = 'RESUMNATIVEK6UPDATECURRENTOUTERMLP1'
FRESH = 'RESUMNATIVEK6RESTOREV6CURRENTOUTERMLP1'


def resolved_argv(packet, key, packet_sha, review_sha):
    replacements = {'ROOT_FILL_FINAL_PACKET_SHA': packet_sha,
                    'ROOT_FILL_FOCUSED_PEER_SHA': review_sha}
    argv = [replacements.get(value, value) for value in packet[key]]
    common.require(argv[0] == '/usr/bin/python3' and '--execute' in argv
                   and not any('ROOT_FILL_' in value for value in argv),
                   'Exact executable argv with all typed references resolved required')
    return argv


def execute(control_path, control_sha):
    common.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'ROOT controller must hide CUDA')
    control_ref = {'path': str(control_path.resolve()), 'sha256': control_sha}
    control = common.checked(control_ref)
    common.require(control['kind'] == 'ROOT_CURRENT_outer_MLP_exact_once_controller_v1'
                   and control['controller_source'] == common.link(Path(__file__))
                   and control['unchanged_wait_command_source'] == common.link(Path(common.__file__)),
                   'Exact frozen ROOT controller and inherited phase utilities required')
    packet = common.checked(control['source_packet'])
    peer = common.checked(control['independent_review'])
    common.require(packet['kind'] == 'native_CURRENT_outer_MLP_v1_CPU_candidate'
                   and packet['CPU_checks_status'] == 'pass' and packet['GPU_runtime_actions'] == 0
                   and peer['kind'] == 'native_CURRENT_outer_MLP_v1_independent_source_review'
                   and peer['status'] == 'pass_CPU_source_scope_only'
                   and peer['independent_review'] is True
                   and peer['reviewed_packet'] == control['source_packet']
                   and peer['source_sha256'] == packet['source_sha256'], 'Focused reviewed source required')
    recipe = common.checked(control['runtime_recipe'])
    charged_start = common.checked(control['charged_start_anchor'])
    common.require(charged_start['kind'] == 'ROOT_actual_CURRENT_outer_MLP_pre_recipe_charged_clock_anchor_v1'
                   and charged_start['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                   'Actual pre-recipe clock on the current boot required')
    common.require(recipe['outer_MLP_execution']['source_packet'] == control['source_packet']
                   and recipe['outer_MLP_execution']['independent_review'] == control['independent_review'],
                   'Exact separate outer checkpoint descriptor required')
    update, fresh = (LAB / 'experiments' / name for name in (UPDATE, FRESH))
    common.require(not update.exists() and not fresh.exists(), 'Both exact-once namespaces must be unused')
    packet_sha, peer_sha = control['source_packet']['sha256'], control['independent_review']['sha256']
    update_argv = resolved_argv(packet, 'future_ROOT_parent_argv', packet_sha, peer_sha)
    fresh_argv = resolved_argv(packet, 'future_ROOT_original_fresh_argv', packet_sha, peer_sha)
    common.require(update_argv[update_argv.index('--runtime-manifest') + 1] == control['runtime_recipe']['path']
                   and update_argv[update_argv.index('--id') + 1] == UPDATE
                   and fresh_argv[fresh_argv.index('--id') + 1] == FRESH, 'Exact runtime recipe and identities required')
    launch_path = LAB / 'reports/ROOT_actual_CURRENT_outer_MLP_parent_launch_execution_v1.json'
    launch = common.command_once(update_argv, launch_path)
    manifest, owner = (json.loads((update / name).read_text()) for name in ('manifest.json', 'parent_owned_v1.json'))
    common.require(manifest['id'] == UPDATE and manifest['controlled_arm'] == 'candidate'
                   and manifest['production_admission'] is False and manifest['new_rollouts'] == 0
                   and manifest['campaign_counter_mutations'] == 0
                   and launch['result']['original_owner'] == owner, 'Exact admitted diagnostic owner required')
    actual_launch = {**launch, 'actual_launch': launch['result'], 'start_UTC': charged_start['UTC'],
                    'start_monotonic_ns': charged_start['monotonic_ns'],
                    'phase_start_clock_anchor': charged_start, 'phase_end_clock_anchor': launch['end'],
                    'actual_parent_invocation_start_UTC': launch['start']['UTC'],
                    'actual_parent_invocation_start_monotonic_ns': launch['start']['monotonic_ns'],
                    'charged_interval_start_scope': charged_start['scope'],
                    'exact_candidate_parent_duration_claimed': False, 'timing_is_upper_bound_interval': False}
    actual_launch_path = update / 'ROOT_actual_update_launch_execution_v1.json'
    common.create(actual_launch_path, actual_launch)
    common.wait_natural(owner)
    common.command_once(packet['update_natural_closure'], update / 'ROOT_actual_update_natural_closure_execution_v1.json')
    fresh_launch = common.command_once(fresh_argv, update / 'ROOT_actual_original_factory_fresh_launch_execution_v1.json')
    fresh_owner = json.loads((fresh / 'parent_owned_v1.json').read_text())
    common.require(fresh_launch['result']['original_owner'] == fresh_owner, 'Exact new original-factory fresh owner required')
    common.wait_natural(fresh_owner)
    closure = common.command_once(packet['original_fresh_natural_closure'], fresh / 'ROOT_actual_original_factory_fresh_closure_execution_v1.json')
    complete_path = update / 'ROOT_actual_update_export_original_factory_fresh_complete_v1.json'
    common.create(complete_path, {'kind': 'ROOT_actual_CURRENT_matched_arm_complete_v1', 'status': 'pass',
        'arm': 'candidate', 'control': control_ref, 'update_manifest': common.link(update / 'manifest.json'),
        'update_owner': common.link(update / 'parent_owned_v1.json'),
        'actual_update_launch_execution': common.link(actual_launch_path),
        'update_closure': common.link(update / 'root_actual_complete_update_export_v1.json'),
        'fresh_closure': closure['result']['proof'], 'end_UTC': closure['end']['UTC'],
        'phase_end_clock_anchor': closure['end'], 'all_GPU_phases_complete': True,
        'new_rollouts': 0, 'campaign_counter_mutations': 0, 'optimizer_update_diagnostic_only': 1})
    prior = common.checked(control['saved_eight_cycle_qualification'])
    inputs = {**prior['inputs'], 'candidate': {'arm_complete': common.link(complete_path)},
              'new_execution_source_packet': control['source_packet'],
              'new_execution_independent_review': control['independent_review']}
    inputs_path = LAB / 'reports/ROOT_actual_native_CURRENT_outer_MLP_closed_inputs_v1.json'
    common.create(inputs_path, inputs)
    output = LAB / 'reports/ROOT_actual_native_CURRENT_outer_MLP_cycle_qualification_v1.json'
    common.command_once(['/usr/bin/python3', packet['full_closed_reader'], '--execute', '--inputs', str(inputs_path),
                         '--inputs-sha', common.sha(inputs_path), '--output', str(output)],
                        LAB / 'reports/ROOT_actual_native_CURRENT_outer_MLP_verification_execution_v1.json')
    print(json.dumps({'event': 'actual_outer_MLP_cycle_verified', 'proof': common.link(output)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--control', type=Path)
    parser.add_argument('--control-sha')
    args = parser.parse_args()
    if args.execute:
        common.require(args.control is not None and args.control_sha, 'Typed frozen control required')
        execute(args.control, args.control_sha)
    else:
        print(json.dumps({'status': 'CPU_source_only', 'GPU_actions': 0, 'service_actions': 0}))


if __name__ == '__main__':
    main()
