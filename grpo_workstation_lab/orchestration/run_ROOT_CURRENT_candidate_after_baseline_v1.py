"""ROOT-only one-time candidate handoff after the actual baseline fresh closure."""
import argparse
import json
from pathlib import Path
import time

import run_ROOT_CURRENT_update_fresh_controlled_arm_v2 as phases

R = phases.R
L = phases.L
BASE = L / 'experiments/RESUMNATIVEK6UPDATECURRENTBASE1'
FAST = L / 'experiments/RESUMNATIVEK6UPDATECURRENTFAST1'
COMPLETE = BASE / 'ROOT_actual_update_export_original_factory_fresh_complete_v1.json'
FROZEN_KEYS = ('shared_backing_plan', 'actual_attention_stream_components',
    'MLP_caller_source_review', 'actual_MLP_component_terminal', 'actual_MLP_component_lease_close')


def validate_baseline(control, complete):
    baseline = phases.checked(control['baseline_controller'])
    phases.require(complete['kind'] == 'ROOT_actual_CURRENT_matched_arm_complete_v1'
        and complete['status'] == 'pass' and complete['arm'] == 'baseline'
        and complete['control'] == control['baseline_controller']
        and complete['all_GPU_phases_complete'] is True
        and complete['new_rollouts'] == complete['campaign_counter_mutations'] == 0
        and all(complete[key] == baseline[key] for key in
            ('update_manifest', 'update_owner', 'actual_update_launch_execution')),
        'Actual original baseline complete-arm binding required')
    update = phases.checked(complete['update_closure'])
    fresh = phases.checked(complete['fresh_closure'])
    phases.require(update['status'] == 'pass' and update['actual_optimizer_updates'] == 5
        and update['original_worker_epoch_gone'] is True and update['selected_GPU_apps_absent'] is True
        and update['raw_gradients_rehashed'] is True
        and fresh['kind'] == 'ROOT_actual_CURRENT_original_factory_fresh_natural_terminal_v1'
        and fresh['status'] == 'pass' and fresh['restored_updates_completed'] == 5
        and fresh['optimizer_steps'] == fresh['shared_backing_readers'] == 0
        and (fresh['sequence_tokens'], fresh['action_tokens']) == (1597, 295)
        and fresh['original_worker_epochs_gone'] is True and fresh['selected_GPU_apps_absent'] is True,
        'Actual closed baseline update and original-factory all-six fresh resume required')
    return baseline


def candidate_argv(saved, parent, packet, recipe):
    argv = list(saved['argv'])
    phases.require(argv[0] == '/usr/bin/python3' and argv.count('--execute') == 1
        and argv[argv.index('--controlled-arm') + 1] == 'baseline'
        and argv[argv.index('--id') + 1] == BASE.name,
        'Exact saved baseline command required')
    argv[1] = parent['path']
    for key, value in (('--parent-packet-sha', packet['sha256']), ('--controlled-arm', 'candidate'),
            ('--runtime-manifest', str(recipe)), ('--id', FAST.name)):
        argv[argv.index(key) + 1] = value
    return argv


def execute(path):
    control = json.loads(path.read_text())
    phases.require(control['kind'] == 'ROOT_CURRENT_candidate_after_baseline_control_v1'
        and control['handoff_source'] == phases.link(Path(__file__)), 'Exact ROOT handoff source required')
    peer = phases.checked(control['independent_handoff_peer'])
    phases.require(peer['independent_review'] is True and peer['status'] == 'pass_CPU_source_scope_only'
        and peer['reviewed_source'] == control['handoff_source'], 'Exact handoff source peer required')
    packet = phases.checked(control['candidate_parent_CPU_packet'])
    parent_peer = phases.checked(control['candidate_parent_peer'])
    phases.require(parent_peer['independent_review'] is True and parent_peer['status'] == 'pass_CPU_source_scope_only'
        and parent_peer['reviewed_packet'] == control['candidate_parent_CPU_packet']
        and parent_peer['source_sha256'] == packet['source_sha256']
        and phases.sha(control['candidate_parent']['path']) == control['candidate_parent']['sha256'],
        'Exact reviewed candidate parent required')
    phases.require(not FAST.exists() and not (L / 'experiments/RESUMNATIVEK6RESTOREV6CURRENTFAST1').exists(),
        'Candidate namespaces must be unconsumed')
    while not COMPLETE.exists():
        print(json.dumps({'event': 'waiting_actual_baseline_update_and_fresh_closure',
            'UTC': phases.anchor()['UTC']}), flush=True)
        time.sleep(30)
    start = phases.anchor()
    complete = json.loads(COMPLETE.read_text())
    baseline = validate_baseline(control, complete)
    frozen = phases.checked(control['earned_BASE_manifest'])
    recipe = {key: frozen[key] for key in FROZEN_KEYS}
    recipe.update(phases.checked(control['baseline_runtime_recipe']))
    recipe.update(actual_BASE_cycle_qualification=control['earned_BASE_qualification'],
        original_CURRENT_baseline_closure=phases.link(BASE / 'root_actual_CURRENT_baseline_before_candidate_v1.json'),
        metadata_sidecar_provenance=packet['metadata_sidecar_provenance'])
    recipe_path = L / 'reports/ROOT_native_CURRENT_candidate_runtime_recipe_v1.json'
    phases.create(recipe_path, recipe)
    argv = candidate_argv(phases.checked(control['baseline_launch_command']),
        control['candidate_parent'], control['candidate_parent_CPU_packet'], recipe_path)
    raw_path = L / 'reports/ROOT_actual_native_CURRENT_candidate_parent_launch_execution_v1.json'
    raw = phases.command_once(argv, raw_path)
    end = raw['end']
    launch_path = L / 'reports/ROOT_actual_native_CURRENT_candidate_launch_execution_v1.json'
    phases.create(launch_path, {'start_UTC': start['UTC'], 'end_UTC': end['UTC'],
        'start_monotonic_ns': start['monotonic_ns'],
        'elapsed_seconds': (end['monotonic_ns'] - start['monotonic_ns']) / 1e9,
        'phase_start_clock_anchor': start, 'phase_end_clock_anchor': end,
        'returncode': raw['returncode'], 'actual_launch': raw['result'],
        'stdout': raw['stdout'], 'stderr': raw['stderr'], 'raw_parent_execution': phases.link(raw_path),
        'handoff_control': phases.link(path), 'actual_baseline_complete': phases.link(COMPLETE)})
    candidate_control = dict(baseline)
    candidate_control.update(arm='candidate', actual_update_launch_execution=phases.link(launch_path),
        update_manifest=phases.link(FAST / 'manifest.json'), update_owner=phases.link(FAST / 'parent_owned_v1.json'),
        baseline_start_monotonic_ns_recorded=False, candidate_start_monotonic_ns_recorded=True)
    controller_path = L / 'reports/ROOT_actual_CURRENT_candidate_update_fresh_controller_recipe_v1.json'
    phases.create(controller_path, candidate_control)
    print(json.dumps({'event': 'actual_candidate_launched_original_update_fresh_controller_armed',
        'launch': phases.link(launch_path), 'control': phases.link(controller_path)}), flush=True)
    phases.execute(controller_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.execute:
        execute(args.control.resolve())
    else:
        print(json.dumps({'status': 'CPU_dry_one_time_candidate_after_actual_baseline_fresh', 'GPU_actions': 0}))


if __name__ == '__main__':
    main()
