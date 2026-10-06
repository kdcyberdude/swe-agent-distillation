"""ROOT continuation of the closed update after an argv-only fresh-launch repair."""
import contextlib
import io
import json
import os
from pathlib import Path

import run_ROOT_CURRENT_update_fresh_controlled_arm_v1 as common

LAB = common.L
UPDATE = LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTOUTERMLP1'
FRESH = LAB / 'experiments/RESUMNATIVEK6RESTOREV6CURRENTOUTERMLP1'
CONTROL = {'path': str(LAB / 'reports/ROOT_CURRENT_outer_MLP_exact_once_controller_recipe_v1.json'),
           'sha256': '04e7b54ea1b7c70d481443fb8477e684cc3d2277fc5ea562eacc8b8f0c70e73a'}
CORRECTION = {'path': str(LAB / 'reports/ROOT_native_CURRENT_outer_MLP_fresh_V6_review_argument_correction_v1.json'),
              'sha256': '3355def4f1b6d04858863bc3a3db0bcbcf52a27da20da6a3de9212859c708da8'}
LAUNCH = {'path': str(UPDATE / 'ROOT_actual_original_factory_fresh_launch_execution_v2.json'),
          'sha256': 'a8e144fb9fa731999938ea56260624df1a979113a289506c6ed60dae56c06f2b'}


def phase(argv, path):
    with contextlib.redirect_stdout(io.StringIO()):
        result = common.command_once(argv, path)
    print(json.dumps({'event': 'continued_phase_closed', 'execution': common.link(path)}), flush=True)
    return result


def execute():
    common.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'ROOT continuation must hide CUDA')
    control, correction, launch = (common.checked(ref) for ref in (CONTROL, CORRECTION, LAUNCH))
    packet = common.checked(control['source_packet'])
    common.require(launch['returncode'] == 0 and launch['argv'] == correction['corrected_original_parent_execute_argv']
                   and correction['source_or_math_edits'] == 0, 'Only the exact successful argv correction admitted')
    failed = common.checked(correction['actual_failure'])
    common.require(failed['returncode'] != 0, 'Original failed fresh launch must remain preserved')
    common.require([i for i, (a, b) in enumerate(zip(failed['argv'], launch['argv'])) if a != b]
                   == correction['changed_argv_positions']
                   and len(failed['argv']) == len(launch['argv']), 'Only two actor review argument values may change')
    owner = json.loads((FRESH / 'parent_owned_v1.json').read_text())
    common.require(launch['result']['original_owner'] == owner, 'Exact corrected fresh owner required')
    complete_path = UPDATE / 'ROOT_actual_update_export_original_factory_fresh_complete_v1.json'
    common.require(not complete_path.exists(), 'Create-only exact-once continuation required')
    common.wait_natural(owner)
    closure = phase(packet['original_fresh_natural_closure'], FRESH / 'ROOT_actual_original_factory_fresh_closure_execution_v1.json')
    common.create(complete_path, {'kind': 'ROOT_actual_CURRENT_matched_arm_complete_v1', 'status': 'pass',
        'arm': 'candidate', 'control': CONTROL, 'update_manifest': common.link(UPDATE / 'manifest.json'),
        'update_owner': common.link(UPDATE / 'parent_owned_v1.json'),
        'actual_update_launch_execution': common.link(UPDATE / 'ROOT_actual_update_launch_execution_v1.json'),
        'update_closure': common.link(UPDATE / 'root_actual_complete_update_export_v1.json'),
        'fresh_closure': closure['result']['proof'], 'end_UTC': closure['end']['UTC'],
        'phase_end_clock_anchor': closure['end'], 'all_GPU_phases_complete': True,
        'new_rollouts': 0, 'campaign_counter_mutations': 0, 'optimizer_update_diagnostic_only': 1,
        'preserved_failed_fresh_launch': correction['actual_failure'], 'argv_correction': CORRECTION,
        'corrected_fresh_launch': LAUNCH, 'continuation_source': common.link(Path(__file__)),
        'failure_and_repair_gap_charged_from_original_start': True})
    prior = common.checked(control['saved_eight_cycle_qualification'])
    inputs = {**prior['inputs'], 'candidate': {'arm_complete': common.link(complete_path)},
              'new_execution_source_packet': control['source_packet'],
              'new_execution_independent_review': control['independent_review']}
    inputs_path = LAB / 'reports/ROOT_actual_native_CURRENT_outer_MLP_closed_inputs_v1.json'
    common.create(inputs_path, inputs)
    output = LAB / 'reports/ROOT_actual_native_CURRENT_outer_MLP_cycle_qualification_v1.json'
    phase(['/usr/bin/python3', packet['full_closed_reader'], '--execute', '--inputs', str(inputs_path),
           '--inputs-sha', common.sha(inputs_path), '--output', str(output)],
          LAB / 'reports/ROOT_actual_native_CURRENT_outer_MLP_verification_execution_v1.json')
    print(json.dumps({'event': 'actual_outer_MLP_cycle_verified', 'proof': common.link(output)}), flush=True)


if __name__ == '__main__':
    execute()
