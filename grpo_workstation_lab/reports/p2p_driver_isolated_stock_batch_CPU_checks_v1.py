"""Focused pure-source checks; fake cycle fixtures never become runtime evidence."""
import builtins
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
original_import = builtins.__import__


def no_gpu_import(name, *args, **kwargs):
    if name.split('.')[0] in ('torch', 'pynvml', 'cupy'):
        raise AssertionError('GPU library imported during CPU checks')
    return original_import(name, *args, **kwargs)


def refuses(call, message):
    try: call()
    except RuntimeError as error:
        assert message in str(error), str(error)
    else: raise AssertionError('Expected refusal: ' + message)


with patch('builtins.__import__', side_effect=no_gpu_import):
    import p2p_driver_isolated_stock_batch_parent_v1 as parent
    import p2p_driver_isolated_stock_batch_worker_v1 as worker
    import p2p_driver_isolated_stock_batch_close_v1 as closure
    config = parent.controls.load(parent.CONFIG)
    checks = []
    parent.validate_manifest(config)
    wrong = copy.deepcopy(config)
    wrong['resource_request']['physical_gpu_indices'][-1] = 6
    wrong['resource_request']['gpu_uuids'][-1] = 'GPU-de4ab831-1ea8-9d1b-1077-336952bb134c'
    refuses(lambda: parent.validate_manifest(wrong), 'GPU6 excluded')
    wrong = copy.deepcopy(config); wrong['command'][3] = 'CUDA_VISIBLE_DEVICES=6'
    refuses(lambda: parent.validate_manifest(wrong), 'GPU6 excluded')
    checks.append('GPU6_resource_and_command_refused')

    summary = {'kind': 'ROOT_actual_sixth_native_update_export_fresh_resume_v1', 'status': 'pass',
        'current_boot_id': parent.BOOT, 'campaign_training_iterations_complete': 6,
        'campaign_optimizer_updates_complete': 6, 'all6_fresh_resume_exact': True,
        'fresh_resume_optimizer_steps': 0, 'policy_version': 'native-p6',
        'remaining_training_iterations': 0,
        'export': str(parent.LAB / 'experiments/RESUMNATIVEK6UPDATE6/updated')}
    parent.validate_summary(summary)
    for key, value in (('campaign_optimizer_updates_complete', 5), ('all6_fresh_resume_exact', False),
                       ('fresh_resume_optimizer_steps', 1), ('policy_version', 'native-p5')):
        wrong = dict(summary); wrong[key] = value
        refuses(lambda: parent.validate_summary(wrong), 'Actual sixth')
    checks.append('sixth_update_and_all6_fresh_proof_required')

    owners = [{'unit': 'unit-' + str(i), 'main_pid': 100 + i} for i in range(2)]
    state = {'active_lab_jobs': [], 'leases': [
        {'id': name, 'unit': owner['unit'], 'main_pid_at_launch': str(owner['main_pid']),
         'state_at_launch': 'ended', 'ended': True} for name, owner in zip(parent.NAMES, owners)]}
    assert len(parent.validate_ended_leases(state, owners)) == 2
    for alteration in ('active', 'wrong_epoch', 'missing'):
        wrong = copy.deepcopy(state)
        if alteration == 'active': wrong['active_lab_jobs'].append({'id': parent.NAMES[1]})
        if alteration == 'wrong_epoch': wrong['leases'][0]['main_pid_at_launch'] = '999'
        if alteration == 'missing': wrong['leases'].pop()
        refuses(lambda: parent.validate_ended_leases(wrong, owners), 'Both exact')
    checks.append('both_exact_ended_leases_required')

    def bomb(*args, **kwargs): raise AssertionError('Live gate reached before actual sixth proof')
    with patch.object(parent, 'stock_gate', side_effect=bomb), \
         patch.object(parent, 'review_gate', side_effect=bomb), \
         patch.object(parent.controls, 'live_preflight', side_effect=bomb), \
         patch.object(parent.controls, 'launch_owned', side_effect=bomb):
        refuses(lambda: parent.admit(config, None, None, None), 'before live resources')
    checks.append('missing_saved_sixth_proof_refused_before_all_live_gates')

    # The original summary links UPDATE6 terminal through its export phase.
    phase_path = parent.LAB / 'experiments/RESUMNATIVEK6UPDATE6/root_actual_complete_update_export_v1.json'
    metadata = {}; proof_pins = {}; cycle_summary = dict(summary)
    cycle_summary['source_and_raw_proofs'] = proof_pins
    cycle_summary['update_export_phase'] = {'path': str(phase_path), 'sha256': 'phase-sha'}
    metadata[parent.SUMMARY] = cycle_summary
    phase = {'kind': 'ROOT_actual_native_update6_export_phase_v1', 'status': 'pass_update_export_only',
        'actual_optimizer_updates': 6, 'current_boot_id': parent.BOOT,
        'fresh_all6_resume_verified': False, 'source_and_raw_proofs': {}}
    metadata[phase_path] = phase
    fixture_owners = []; fixture_leases = []
    hashes = {parent.SUMMARY: 'summary-sha', phase_path: 'phase-sha'}
    for index, name in enumerate(parent.NAMES):
        owner_path = parent.LAB / 'experiments' / name / 'parent_owned_v1.json'
        terminal_path = owner_path.parent / 'fixture_terminal.json'
        epoch = (parent.UPDATE_EPOCH, parent.P6_EPOCH)[index]
        owner = {'main_pid': epoch[0], 'main_start_ticks': epoch[1], 'invocation_id': epoch[2],
            'unit': 'grpo-lab-' + name.lower() + '.service'}
        metadata[owner_path] = owner; fixture_owners.append(owner)
        hashes[owner_path] = 'owner-' + str(index); hashes[terminal_path] = 'terminal-' + str(index)
        proof_pins[str(owner_path.relative_to(parent.ROOT))] = hashes[owner_path]
        metadata[terminal_path] = {'original_owner': owner, 'all_original_workers_gone': True,
            'selected_GPU_apps_absent': True, 'service_actions': 0}
        target = phase['source_and_raw_proofs'] if index == 0 else proof_pins
        target[str(terminal_path.relative_to(parent.ROOT))] = hashes[terminal_path]
        if index == 0: phase['terminal'] = {'path': str(terminal_path), 'sha256': hashes[terminal_path]}
        fixture_leases.append({'id': name, 'unit': owner['unit'], 'main_pid_at_launch': str(owner['main_pid']),
            'state_at_launch': 'ended', 'ended': True, 'terminal_proof': str(terminal_path),
            'terminal_proof_sha256': hashes[terminal_path]})
    metadata[parent.controls.lease.STATE] = {'leases': fixture_leases, 'active_lab_jobs': []}
    with patch.object(Path, 'is_file', return_value=True), \
         patch.object(parent.p, 'sha', side_effect=lambda path: hashes[Path(path)]), \
         patch.object(parent.controls, 'load', side_effect=lambda path: copy.deepcopy(metadata[Path(path)])):
        gate = parent.cycle_gate('summary-sha')
        assert gate['actual_optimizer_updates'] == 6 and len(gate['exact_ended_leases']) == 2
        phase['actual_optimizer_updates'] = 5
        refuses(lambda: parent.cycle_gate('summary-sha'), 'Actual sixth update/export phase')
    checks.append('original_two_hop_UPDATE6_terminal_chain_supported')

    ready = parent.controls.load(worker.READY); cases = worker.commands()
    assert [c['name'] for c in cases] == ['pair0_bandwidth', 'pair0_correctness', 'NCCL_default',
        'NCCL_disabled', 'pair1_bandwidth', 'pair1_correctness', 'pair2_bandwidth', 'pair2_correctness']
    for pair_index, case_index in ((0, 0), (1, 4), (2, 6)):
        pair = ready['future_pair_commands'][pair_index]
        for offset, label in enumerate(('bandwidth', 'correctness')):
            assert cases[case_index + offset]['argv'] == pair[label + '_argv']
            assert cases[case_index + offset]['environment'] == pair['environment']
    for index, original in enumerate(ready['future_NCCL_controls']):
        case = cases[2 + index]
        assert case['argv'] == [a.replace('ROOT_ALLOCATED_FREE_PORT', '29821') for a in original['argv']]
        assert case['environment'] == original['environment']
        assert case['remove_from_child_environment'] == original['remove_from_child_environment']
    assert cases[2]['remove_from_child_environment'] == ['NCCL_P2P_DISABLE']
    assert cases[3]['environment']['NCCL_P2P_DISABLE'] == '1'
    assert all(set(c['environment']['CUDA_VISIBLE_DEVICES'].split(',')) <= set(parent.UUIDS) for c in cases)
    checks.append('original_commands_environments_and_owned_masks_preserved')

    assert worker.classify(cases[1], 2, 'Test waived') == 'unsupported_or_waived'
    assert worker.classify(cases[0], 0, 'CANNOT Access Peer') == 'bandwidth_recorded_peer_unsupported'
    assert worker.classify(cases[1], 0, 'No receipt') == 'missing_correctness_receipt'
    assert worker.classify(cases[1], 0, 'Test passed') == 'P2P_correctness_pass'
    assert worker.classify(cases[2], 1, '') == 'command_failed'
    checks.append('unsupported_and_missing_correctness_never_pass')

    outcome = closure.classify({'Result': 'timeout', 'ExecMainStatus': '15'}, None, None, config, {})
    assert outcome['classification'] == 'runtime_failure'
    assert outcome['numerical_project_qualified'] is False and outcome['patched_driver_qualified'] is False
    checks.append('partial_runtime_failure_can_close_without_qualification')

    with patch.object(parent, 'build', return_value=config), \
         patch.object(parent.controls, 'live_preflight', side_effect=bomb), \
         patch.object(parent.controls, 'launch_owned', side_effect=bomb), \
         patch.object(closure, 'close', side_effect=bomb), \
         patch.object(worker, 'run', side_effect=bomb):
        for module in (parent, worker, closure):
            output = io.StringIO()
            with patch.object(sys, 'argv', [module.__file__]), redirect_stdout(output): module.main()
            assert json.loads(output.getvalue())['CPU_dry_only'] is True
    checks.append('all_three_defaults_hold_before_runtime')

print(json.dumps({'kind': 'p2p_driver_isolated_stock_batch_CPU_checks_v1',
    'CPU_tests_passed': len(checks), 'checks': checks, 'CUDA_initialized': False,
    'actual_cycle_fixtures': False, 'runtime_actions': 0, 'stock_or_patch_GPU_executions': 0}, sort_keys=True))
