"""ROOT once-only FAST2 startup repair, reusing the fully closed CURRENT baseline."""
import argparse
from pathlib import Path
from types import FunctionType
import run_ROOT_CURRENT_update_fresh_controlled_arm_v2 as phase
import run_ROOT_CURRENT_candidate_after_baseline_v1 as previous

LAB = phase.L
FAST = LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTFAST2'
PARENT = {'path': str(LAB / 'orchestration/launch_native_CURRENT_shared_MLP_stream_cycle_parent_v5.py'),
    'sha256': 'b7450eeedff80209e9d958432b67d2948303bef8577f936084ff861cb89a5974'}
PACKET = {'path': str(LAB / 'reports/native_CURRENT_shared_MLP_stream_parent_v5_CPU_readiness.json'),
    'sha256': '0a5e424c544f7f1468dc57cc00a67df6a46e24b6eb00494d2d70c002fc535c95'}


def execute():
    start = phase.anchor()
    phase.require(not FAST.exists() and not (LAB / 'experiments/RESUMNATIVEK6RESTOREV6CURRENTFAST2').exists(),
        'Fresh unconsumed FAST2 namespaces required')
    packet = phase.checked(PACKET)
    phase.require(phase.sha(PARENT['path']) == PARENT['sha256']
        and packet['exact_candidate_identity'] == FAST.name and packet['numeric_source_changed'] is False
        and packet['CPU_checks']['tests_passed'] == 12 and packet['CPU_checks']['CUDA_initialized'] is False,
        'Exact focused environment repair and unchanged numerical core required')
    failure = LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTFAST1/root_actual_exact_pre_builder_failure_lease_closed_v1.json'
    ended = phase.checked(phase.link(failure))
    phase.require(ended['ended_lease']['ended'] is True and ended['ended_lease']['state_at_launch'] == 'ended'
        and ended['service_actions'] == ended['campaign_counter_mutations'] == 0,
        'Exact failed predecessor must be closed')
    old_control = phase.checked(phase.link(LAB / 'reports/ROOT_actual_CURRENT_candidate_after_baseline_control_v1.json'))
    complete = phase.checked(phase.link(previous.COMPLETE))
    previous.validate_baseline(old_control, complete)
    recipe = phase.checked(phase.link(LAB / 'reports/ROOT_native_CURRENT_candidate_runtime_recipe_v1.json'))
    phase.require(recipe['metadata_sidecar_provenance'] == packet['metadata_sidecar_provenance']
        if 'metadata_sidecar_provenance' in packet else recipe['metadata_sidecar_provenance']['source_packet'] == packet['candidate_metadata_packet'],
        'Unchanged candidate metadata provenance required')
    recipe_path = LAB / 'reports/ROOT_native_CURRENT_candidate_FAST2_runtime_recipe_v1.json'
    phase.create(recipe_path, recipe)
    argv_builder = FunctionType(previous.candidate_argv.__code__,
        {**previous.candidate_argv.__globals__, 'FAST': FAST}, argdefs=previous.candidate_argv.__defaults__)
    argv = argv_builder(phase.checked(old_control['baseline_launch_command']), PARENT, PACKET, recipe_path)
    command_path = LAB / 'reports/ROOT_native_CURRENT_candidate_FAST2_launch_command_v1.json'
    phase.create(command_path, {'kind': 'ROOT_CURRENT_FAST2_environment_repair_command_v1',
        'argv': argv, 'parent': PARENT, 'focused_CPU_packet': PACKET,
        'actual_baseline_complete': phase.link(previous.COMPLETE), 'failed_predecessor_lease_close': phase.link(failure),
        'ROOT_source': phase.link(Path(__file__)), 'phase_start_clock_anchor': start,
        'baseline_rerun': False, 'new_rollouts': 0, 'campaign_counter_mutations': 0})
    raw_path = LAB / 'reports/ROOT_actual_native_CURRENT_candidate_FAST2_parent_launch_execution_v1.json'
    raw = phase.command_once(argv, raw_path); end = raw['end']
    launch = LAB / 'reports/ROOT_actual_native_CURRENT_candidate_FAST2_launch_execution_v1.json'
    phase.create(launch, {'start_UTC': start['UTC'], 'end_UTC': end['UTC'],
        'start_monotonic_ns': start['monotonic_ns'], 'elapsed_seconds': (end['monotonic_ns'] - start['monotonic_ns']) / 1e9,
        'phase_start_clock_anchor': start, 'phase_end_clock_anchor': end,
        'returncode': raw['returncode'], 'actual_launch': raw['result'], 'stdout': raw['stdout'], 'stderr': raw['stderr'],
        'raw_parent_execution': phase.link(raw_path), 'command': phase.link(command_path),
        'actual_baseline_complete': phase.link(previous.COMPLETE), 'failed_predecessor_lease_close': phase.link(failure),
        'failed_predecessor_cost_included_in_matched_successful_arm': False})
    print(phase.json.dumps({'event': 'actual_FAST2_candidate_launched', 'launch': phase.link(launch),
        'owner': phase.link(FAST / 'parent_owned_v1.json'), 'manifest': phase.link(FAST / 'manifest.json')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--execute', action='store_true')
    if parser.parse_args().execute: execute()
    else: print(phase.json.dumps({'CPU_dry_only': True, 'runtime_actions': 0}))
