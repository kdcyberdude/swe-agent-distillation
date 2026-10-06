"""ROOT finalize already successful update/fresh receipts after a key mismatch."""
import argparse
from pathlib import Path
import run_ROOT_CURRENT_update_fresh_controlled_arm_v1 as common


def execute(path, digest):
    ref = {'path': str(path.resolve()), 'sha256': digest}
    control = common.checked(ref)
    update = common.L / 'experiments/RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP2'
    fresh = common.L / 'experiments/RESUMNATIVEK6RESTOREV6CURRENTASSIGNEDSIXPREP2'
    update_execution = {'path': str(update / 'ROOT_actual_update_natural_closure_execution_v1.json'),
        'sha256': '27e841c462a26732af72ae427e0b127685600f9d3507255ec2b30a6db12ec735'}
    fresh_execution = {'path': str(fresh / 'ROOT_actual_original_factory_fresh_closure_execution_v1.json'),
        'sha256': '70489fc8cebee15688165e2b7cde439ca9e9b69e15af85832c0d72b5e8a3e6e1'}
    closed, restored = common.checked(update_execution), common.checked(fresh_execution)
    update_proof = common.link(update / 'root_actual_complete_update_export_v1.json')
    common.require(closed['returncode'] == restored['returncode'] == 0
        and closed['result']['update_phase'] == update_proof
        and 'proof' not in closed['result'] and restored['result']['status'] == 'pass',
        'Exact successful closure receipts and isolated key mismatch required')
    for spec in (update_proof, restored['result']['proof']):
        row = common.checked(spec)
        common.require(row['status'] == 'pass' and row['ended_lease']['ended'] is True,
            'Both original GPU phases must already have naturally closed')
    packet, peer = common.checked(control['source_packet']), common.checked(control['independent_review'])
    common.require(peer['reviewed_packet'] == control['source_packet']
        and peer['source_sha256'] == packet['source_sha256'], 'Original source review changed')
    failure = update / 'ROOT_actual_controller_result_key_failure_v1.json'
    common.create(failure, {'status': 'metadata_controller_failed_after_both_GPU_phases_passed',
        'error': "KeyError: proof; original update closure returns update_phase",
        'failed_controller_source': control['controller_source'], 'control': ref,
        'update_closure_execution': update_execution, 'fresh_closure_execution': fresh_execution,
        'repair_source': common.link(Path(__file__)), 'GPU_phase_reruns': 0,
        'original_charged_start_retained': True, 'clock': common.anchor()})
    end = common.anchor()
    complete = update / 'ROOT_actual_update_export_original_factory_fresh_complete_v1.json'
    common.create(complete, {'kind': 'ROOT_actual_CURRENT_matched_arm_complete_v1', 'status': 'pass', 'arm': 'candidate',
        'control': ref, 'update_manifest': common.link(update / 'manifest.json'),
        'update_owner': common.link(update / 'parent_owned_v1.json'),
        'actual_update_launch_execution': common.link(update / 'ROOT_actual_update_launch_execution_v1.json'),
        'update_closure': update_proof, 'fresh_closure': restored['result']['proof'],
        'end_UTC': end['UTC'], 'phase_end_clock_anchor': end, 'all_GPU_phases_complete': True,
        'new_rollouts': 0, 'campaign_counter_mutations': 0, 'optimizer_update_diagnostic_only': 1,
        'metadata_controller_failure_and_repair': common.link(failure)})
    prior = common.checked(control['preceding_qualification'])
    inputs = {**prior['inputs'], 'candidate': {'arm_complete': common.link(complete)},
        'new_execution_source_packet': control['source_packet'], 'new_execution_independent_review': control['independent_review']}
    inputs_path = common.L / 'reports/ROOT_actual_native_CURRENT_assigned_six_preparation_closed_inputs_v2.json'
    common.create(inputs_path, inputs)
    reader = list(control['argv']['reader'])
    reader[reader.index('--inputs') + 1] = str(inputs_path)
    reader[reader.index('--inputs-sha') + 1] = common.sha(inputs_path)
    common.command_once(reader, common.L / 'reports/ROOT_actual_native_CURRENT_assigned_six_preparation_verification_execution_v2.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--control', type=Path); parser.add_argument('--control-sha')
    args = parser.parse_args()
    if args.execute:
        common.require(args.control is not None and args.control_sha, 'Exact original control required')
        execute(args.control, args.control_sha)
    else:
        print('{"status":"CPU_dry_no_actions","GPU_actions":0,"service_actions":0,"lease_actions":0}')
