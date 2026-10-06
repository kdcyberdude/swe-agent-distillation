"""Continue only fresh restore and qualification after the saved CPU failure."""
import json
from pathlib import Path
import run_ROOT_CURRENT_update_fresh_controlled_arm_v1 as common

L = common.L
UPDATE = L / 'experiments/RESUMNATIVEK6UPDATECURRENTCONNECTIONSOUTERMLP1'
FRESH = L / 'experiments/RESUMNATIVEK6RESTOREV6CURRENTCONNECTIONSOUTERMLP1'
CONTROL = L / 'reports/ROOT_CURRENT_connections_outer_MLP_exact_once_controller_recipe_v1.json'
CONTROL_SHA = 'e6e3984445e81ed3e62c092d87a3bc652be2a819a429077f5c4d9ef395a3d2c9'
REPAIR = L / 'orchestration/launch_ROOT_CURRENT_connections_outer_MLP_fresh_metadata_pins_repair_v1.py'
REPAIR_SHA = '16f80ba1671209145b6c4d9761e199528f0f57b228f6d1f2efc34a1d8d823f95'
REVIEW = L / 'reports/ROOT_CURRENT_connections_fresh_binding_root_cause_CPU_review_v2.json'


def execute(review_sha):
    control = common.checked({'path': str(CONTROL), 'sha256': CONTROL_SHA})
    common.require(common.sha(REPAIR) == REPAIR_SHA, 'Exact focused metadata repair required')
    peer = common.checked({'path': str(REVIEW), 'sha256': review_sha})
    common.require(peer['independent_review'] is True and peer['status'] == 'pass_CPU_source_scope_only'
                   and peer['repair_source'] == {'path': str(REPAIR), 'sha256': REPAIR_SHA},
                   'Exact metadata repair peer required')
    closed = json.loads((UPDATE / 'root_actual_complete_update_export_v1.json').read_text())
    common.require(closed['status'] == 'pass' and closed['ended_lease']['ended'] is True
                   and not FRESH.exists(), 'Reuse closed update; fresh namespace must remain unused')
    plan = common.checked(control['corrected_argv_plan'])
    argv = list(plan['original_fresh_argv'])
    argv[1] = str(REPAIR)
    argv.extend(['--repair-review-sha', review_sha])
    launch = common.command_once(argv, UPDATE / 'ROOT_actual_original_factory_fresh_launch_execution_v2.json')
    owner = json.loads((FRESH / 'parent_owned_v1.json').read_text())
    common.require(launch['result']['original_owner'] == owner, 'Exact actual original fresh owner required')
    print(json.dumps({'event': 'original_fresh_resumed_after_metadata_repair', 'owner': owner}), flush=True)
    common.wait_natural(owner)
    closure = common.command_once(plan['original_fresh_natural_closure_argv'],
                                 FRESH / 'ROOT_actual_original_factory_fresh_closure_execution_v1.json')
    end = common.anchor()
    complete = UPDATE / 'ROOT_actual_update_export_original_factory_fresh_complete_v1.json'
    common.create(complete, {'kind': 'ROOT_actual_CURRENT_matched_arm_complete_v1', 'status': 'pass',
        'arm': 'candidate', 'control': {'path': str(CONTROL), 'sha256': CONTROL_SHA},
        'update_manifest': common.link(UPDATE / 'manifest.json'),
        'update_owner': common.link(UPDATE / 'parent_owned_v1.json'),
        'actual_update_launch_execution': common.link(UPDATE / 'ROOT_actual_update_launch_execution_v1.json'),
        'update_closure': common.link(UPDATE / 'root_actual_complete_update_export_v1.json'),
        'fresh_closure': closure['result']['proof'], 'end_UTC': end['UTC'], 'phase_end_clock_anchor': end,
        'all_GPU_phases_complete': True, 'new_rollouts': 0, 'campaign_counter_mutations': 0,
        'optimizer_update_diagnostic_only': 1, 'failed_fresh_launch_and_repair_gap_charged': True,
        'metadata_repair_review': {'path': str(REVIEW), 'sha256': review_sha}})
    prior = common.checked(control['actual_outer_qualification'])
    inputs = {**prior['inputs'], 'candidate': {'arm_complete': common.link(complete)},
        'new_execution_source_packet': control['source_packet'],
        'new_execution_independent_review': control['independent_review']}
    inputs_path = L / 'reports/ROOT_actual_native_CURRENT_connections_outer_MLP_closed_inputs_v1.json'
    common.create(inputs_path, inputs)
    reader = list(plan['reader_argv_after_ROOT_seals_inputs'])
    reader[reader.index('--inputs') + 1] = str(inputs_path)
    reader[reader.index('--inputs-sha') + 1] = common.sha(inputs_path)
    common.command_once(reader, L / 'reports/ROOT_actual_native_CURRENT_connections_outer_MLP_verification_execution_v1.json')
    print(json.dumps({'event': 'actual_connections_cycle_verified_after_metadata_repair'}), flush=True)
