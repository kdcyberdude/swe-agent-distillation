"""Read only the closed RESUMBASESHARED1 evidence; never admit production."""
import argparse
import ast
import copy
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path[:0] = [str(G / 'orchestration'), str(G / 'adapters')]
import launch_BASE_shared_host_cycle_parent_v2 as parent
import BASE_shared_host_cycle_common_v2 as common
import BASE_reuse_actual_closed_baseline_v1 as history
from types import FunctionType

A = G / 'experiments/RESUMBASESHARED1'
ARM = A / common.ARM
require = common.require
FIXED = {
 'manifest.json': '7fe80de225ddb41cc51a9317b9b2551c7e535b2fef0e988c5f027f5237a12e6c',
 'parent_owned_v1.json': '0fc9a28d7c145d6ae6b77817f56ddaf217a3c222ec1472b38b150fb70851730f',
 'parent_admission_v1.json': '31cbc6fdc5c73ac4ccd70a246d6011e9d989fa2d1a38a2c1bda3a093af6aa87b',
 'candidate_cycle_result.json': 'd18767968d286a7a24a6d264c15c3f5af5277853f1b710e113862d6b3394becc',
 'candidate_cycle_completion_untimed.json': '5d2a3fe55cd492206ac43ce4150917aad6cd172e8f6830b58d228a69b6b91d1c',
 'historical_baseline_access_v1.json': '5d5cf95728a309c3d757f1a8d2dbd16b6623e1b1de84d531e85d0f2d96fcf1f2',
 'root_actual_natural_terminal_before_p3_serving_v1.json': '3e4331898966f67e59c68192f243fd9ccba0b13ed512c42a87044c7a319425ef',
 'root_actual_exact_lease_closed_v1.json': '05fd7a6574787e9b714284880d46deea88c49632a7daa43c279b03fe85bcb1c9',
}


def checked(path, digest, pins):
    path = Path(path).resolve()
    require(path.is_relative_to(R), 'Only saved workspace evidence is accepted')
    require(history.stream_sha(path) == digest, 'Saved evidence SHA differs: ' + str(path))
    pins[str(path.relative_to(R))] = digest
    return json.loads(path.read_text())


def linked(spec, pins):
    return checked(spec['path'], spec['sha256'], pins)


def remember(path, pins):
    path = Path(path)
    digest = history.stream_sha(path)
    pins[str(path.relative_to(R))] = digest
    return {'path': str(path), 'sha256': digest}


def saved_phase_verifier():
    """Delegate only live epoch absence to the pinned ROOT terminal receipt."""
    fn = history.cycle.require_phase_rows
    tree = ast.parse(inspect.getsource(fn))
    removed = []
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and ast.unparse(node.target) == 'rank':
            kept = []
            for statement in node.body:
                text = ast.unparse(statement)
                if text == "proc = Path('/proc') / str(row['worker_pid']) / 'stat'" or text.endswith("'Preceding rank process has not closed')"):
                    removed.append(text)
                else:
                    kept.append(statement)
            node.body = kept
    require(len(removed) == 2 and removed[1] == "c.require(not proc.exists() or int(proc.read_text().rsplit(')', 1)[1].split()[19]) != row['worker_start_ticks'], 'Preceding rank process has not closed')",
        'Only the two original live epoch statements may be delegated')
    namespace = {**fn.__globals__, 'PROFILE': common.PROFILE}
    exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), namespace)
    return namespace[fn.__name__]


phase_rows = saved_phase_verifier()


def require_terminal(terminal, lease, owner, report_link):
    require(terminal['kind'] == 'ROOT_actual_BASE_shared_host_cycle_natural_terminal_v1'
        and terminal['original_owner'] == lease['original_owner'] == owner
        and terminal['actual_report'] == report_link
        and terminal['all_original_worker_and_builder_epochs_gone'] is True
        and terminal['selected_GPU_apps_absent'] is True
        and terminal['production_admission'] is False and terminal['service_actions'] == 0
        and terminal['actual_systemd_outcome'] == {'ExecMainStatus': '0', 'Result': 'success'}
        and terminal['actual_terminal'] == {'unit': owner['unit'], 'state': 'inactive', 'main_pid': 0, 'invocation_id': ''},
        'Exact ROOT natural successful terminal required')
    row = lease['ended_lease']
    require(lease['kind'] == 'ROOT_actual_BASE_shared_host_exact_lease_closed_v1'
        and lease['service_actions'] == lease['campaign_counter_mutations'] == 0
        and lease['actual_terminal'] == {'path': str(A / 'root_actual_natural_terminal_before_p3_serving_v1.json'),
            'sha256': FIXED['root_actual_natural_terminal_before_p3_serving_v1.json']}
        and row['ended'] is True and row['state_at_launch'] == 'ended'
        and row['id'] == 'RESUMBASESHARED1' and row['unit'] == owner['unit']
        and row['main_pid_at_launch'] == str(owner['main_pid']) and row['artifact_root'] == str(A)
        and row['terminal_proof'] == lease['actual_terminal']['path']
        and row['terminal_proof_sha256'] == lease['actual_terminal']['sha256'], 'Exact saved owner lease closure required')


def require_timing_memory(report, completion, baseline, owner):
    require(all(report.get(key) == value for key, value in completion.items() if key != 'shared_backing_released_after_all_owned_children_gone')
        and completion['shared_backing_released_after_all_owned_children_gone'] is True,
        'Actual untimed completion must precede backing release/timed result')
    memory = report['actual_owned_memory_before_backing_release']
    require(memory == completion['actual_owned_memory_before_backing_release']
        and memory['cgroup'] == str(Path('/sys/fs/cgroup') / owner['control_group'].lstrip('/'))
        and memory['max_bytes'] == 192 * 2**30
        and 0 <= memory['current_bytes'] <= memory['peak_bytes'] <= 160 * 2**30,
        'Actual saved pre-release whole-owner peak/maximum differs')
    b, s, c = (report[key] for key in ('baseline_complete_elapsed_seconds',
        'original_shared_setup_seconds_charged_each_arm', 'candidate_complete_elapsed_seconds_including_backing_creation'))
    require(b == baseline['observed_baseline_arm_elapsed_seconds'] == 7743.94272846
        and s == baseline['observed_old_shared_setup_seconds'] == 1.694644623
        and math.isfinite(c) and c > 0 and report['charged_elapsed_fraction'] == (c + s) / (b + s)
        and report['half_elapsed_verified'] == ((c + s) <= .5 * (b + s))
        and report['shared_backing_creation_charged_to_candidate'] is True
        and report['shared_backing_release_and_completion_IO_charged_to_candidate'] is True
        and report['serving_sync_and_rollouts_included'] is False,
        'Observed captured-cycle charging and half-elapsed decision differ')


def physical_states(rows, metadata, pins):
    """Reuse original physical verifier, with actual arm path and copied RNG fact."""
    tree = ast.parse(inspect.getsource(history._verify_physical_states))
    changes = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and ast.unparse(node) == "initial['baseline_initial_state_copy_verified'] is False":
            node.comparators[0].value = True; changes += 1
    require(changes == 1, 'Only the actual copied-initial-state fact may change')
    namespace = {**history._verify_physical_states.__globals__, 'BASELINE': ARM}
    exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), namespace)
    namespace['_verify_physical_states'](rows, metadata, pins)


def verify():
    began = time.monotonic_ns(); pins = {}
    fixed = {name: checked(A / name, digest, pins) for name, digest in FIXED.items()}
    manifest, owner = fixed['manifest.json'], fixed['parent_owned_v1.json']
    report, completion = fixed['candidate_cycle_result.json'], fixed['candidate_cycle_completion_untimed.json']
    terminal, lease = fixed['root_actual_natural_terminal_before_p3_serving_v1.json'], fixed['root_actual_exact_lease_closed_v1.json']
    require_terminal(terminal, lease, owner, {'path': str(A / 'candidate_cycle_result.json'), 'sha256': FIXED['candidate_cycle_result.json']})
    require(manifest['id'] == 'RESUMBASESHARED1' and manifest['kind'] == common.KIND
        and manifest['diagnostic_runtime_profile'] == common.PROFILE
        and manifest['coordinator_command'] == owner['cmdline']
        and report['status'] == completion['status'] == 'pass'
        and report['owner'] == completion['owner'] == owner
        and report['manifest'] == completion['manifest'] == {'path': str(A / 'manifest.json'), 'sha256': FIXED['manifest.json']}
        and report['diagnostic_runtime_profile'] == common.PROFILE
        and all(manifest[key] is False for key in ('production_admission', 'input_consumption',
            'candidate_checkpoint_consumption', 'real_training_registry_mutation', 'real_campaign_iteration_counter_mutation')),
        'Exact isolated shared BASE source/profile/owner required')
    common.source_review_gate(manifest)
    admission = fixed['parent_admission_v1.json']
    require(admission['root_authorized_once'] is True and admission['manifest_sha256'] == FIXED['manifest.json']
        and admission['aggregate_CPU'] == 24 and admission['aggregate_RAM_GiB'] == 192 and admission['no_swap'] is True
        and admission['diagnostic_optimizer_steps_per_arm'] == 1
        and admission['optimizer_admission'] is False and admission['production_admission'] is False
        and admission['input_consumption'] is False, 'Actual manifest-bound ROOT diagnostic admission required')
    baseline = common.historical_access(manifest)
    require(baseline == fixed['historical_baseline_access_v1.json'], 'Actual saved historical accessor differs')
    for relative, digest in {**manifest['source_sha256'], **baseline['source_and_raw_proofs']}.items():
        path = (R / relative).resolve()
        require(path.is_relative_to(R) and not (path.name.startswith('model') and path.suffix == '.safetensors'), 'Base-model payload rehash is excluded')
        require(history.stream_sha(path) == digest, 'Closed source/raw SHA differs: ' + relative); pins[relative] = digest
    ready_link, ready = common.ready_gate(manifest, owner)
    linked(ready_link, pins); plan = linked(ready['plan'], pins); builds = {}
    require(plan['lengths'] == {'dense': 58573455360, 'packed': 16535715840}
        and len(plan['specs']) == 410 and len(plan['groups']) == 240
        and len(plan['layout']) == len(plan['descriptors']) == 890, 'Exact full410/240 shared layout required')
    for region, link in ready['build_receipts'].items():
        receipt = linked(link, pins); builds[region] = receipt['raw_hashes']['tensor_sha256']
        if 'builder' in receipt: linked(receipt['builder'], pins)
    require(set(builds['dense']) == set(plan['specs']) and len(builds['packed']) == 480, 'Exact actual410/480 creator hashes required')
    rows, epochs = {}, set()
    started_links = {entry['path']: entry['sha256'] for entry in terminal['started_receipts']}
    require(len(started_links) == 12, 'ROOT terminal must pin every distinct started receipt')
    for phase in ('update', 'restore'):
        closed = linked(report['phases'][phase], pins)
        rows[phase], links = phase_rows(manifest, owner, common.ARM, phase, ARM / phase)
        require(closed == {'manifest_sha256': FIXED['manifest.json'], 'invocation_id': owner['invocation_id'],
            'arm': common.ARM, 'phase': phase, 'all6_passed': True, 'torchrun_exit_code': 0, 'rank_results': links},
            'Exact successful six-rank child closure required')
        for rank, row in rows[phase].items():
            linked(links[rank], pins)
            old = history.historical_phase_record(baseline, phase, int(rank))
            require(all(row[key] == old[key] for key in ('uuid', 'pci_bus_id', 'cuda_local_rank'))
                and row['candidate_checkpoint_consumption'] is False
                and row['actual_shared_backing_READY'] == ready_link
                and row['historical_baseline_access'] == manifest['historical_baseline_access'], 'Exact UUID/backing/history identity differs')
            epoch = row['worker_pid'], row['worker_start_ticks']; require(epoch not in epochs, 'Fresh12 epochs required'); epochs.add(epoch)
            start_path = ARM / phase / f'rank_{rank}_started.json'
            start = checked(start_path, started_links[str(start_path)], pins)
            require(all(start[key] == row[key] for key in ('rank', 'arm', 'phase', 'worker_pid', 'worker_start_ticks',
                'invocation_id', 'worker_cgroup', 'uuid', 'pci_bus_id', 'cuda_local_rank', 'manifest_sha256', 'source_sha256',
                'diagnostic_runtime_profile', 'actual_shared_backing_READY', 'historical_baseline_access'))
                and start['optimizer_steps'] == 0, 'Actual pre-step worker identity differs')
            if phase == 'update':
                for filename in ('backward-before-comparison', 'backward', 'comparison-before-step'):
                    path = ARM / phase / f'{filename}-rank{rank}.json'; saved = linked(remember(path, pins), pins)
                    if filename == 'comparison-before-step':
                        require(saved == row['comparison_before_step'] and saved['candidate_optimizer_steps_at_comparison'] == 0, 'Actual pre-step comparison differs')
                    else:
                        require(saved['optimizer_steps'] == 0 and all(saved[key] == row[key] for key in saved
                            if key != 'optimizer_steps'), 'Actual pre-step backward receipt differs')
            else:
                require(row['input_tokens'] == 1561 and row['sampled_actions'] == len(row['sampled_action_scores']) == 259
                    and all(math.isfinite(value) for value in row['sampled_action_scores'])
                    and row['frozen_base_sentinels_unchanged'] is True
                    and row['custom_forward_native_actor_parity_claim'] is False, 'Fresh full segment score proof required')
    exact = common.compare_completed(baseline, {'rows': rows})
    require(report['exact_comparison'] == completion['exact_comparison'] == exact, 'Actual preserved original comparison differs')
    prepared = rows['update']['0']['backward']['cache_profile']['prepared_buffers']
    require(builds['packed'] == {stem + '::' + suffix: record[field] for stem, record in prepared.items()
        for suffix, field in (('q', 'q_sha256'), ('scales', 'scale_sha256'))}, 'Actual creator prepared bytes differ from all6 verified backward groups')
    require_timing_memory(report, completion, baseline, owner)
    export = ARM / 'updated'; metadata = linked(remember(export / 'diagnostic_state.json', pins), pins)
    require(metadata['kind'] == common.STATE_KIND and metadata['arm'] == common.ARM
        and metadata['source_sha256'] == manifest['source_sha256'] and metadata['diagnostic_runtime_profile'] == common.PROFILE
        and metadata['manifest_sha256'] == FIXED['manifest.json'] and metadata['invocation_id'] == owner['invocation_id']
        and metadata['diagnostic_optimizer_updates'] == 1
        and metadata['diagnostic_captured_prepared_sha256'] == history.stream_sha(manifest['benchmark_prepared_rollouts'])
        and not {'contract', 'policy_version', 'updates_completed', 'applied_prepared_sha256'}.intersection(metadata)
        and all(metadata[key] is False for key in ('production_admission', 'input_consumption', 'candidate_checkpoint_consumption')),
        'Truthful non-production diagnostic export required')
    for rank, row in rows['update'].items():
        remember(ARM / 'update' / f'initial-rank{rank}.json', pins)
        for directory, state in (('update/initial_state', row['initial_state']['rank_state_sha256']), ('updated', row['rank_state_sha256'])):
            for name, digest in state.items():
                path = ARM / directory / f'{name}-rank{rank}.pt'
                require(remember(path, pins)['sha256'] == digest, 'Actual physical optimizer/RNG SHA differs')
        require(remember(row['diagnostic_gradients']['path'], pins)['sha256'] == row['diagnostic_gradients']['sha256'], 'Actual raw gradient SHA differs')
    for filename in ('adapter_manifest.json', 'adapter_config.json', 'adapter_model.safetensors'): remember(export / filename, pins)
    common.learner.old.resum.verify_adapter_manifest(export, metadata['adapter_sha256'])
    config = json.loads((export / 'adapter_config.json').read_text())
    require(config['r'] == 32 and config['lora_alpha'] == 64 and config['lora_dropout'] == 0
        and config['target_modules'] == ['q_proj', 'v_proj'] and Path(config['base_model_name_or_path']).resolve() == common.learner.BASE.resolve(), 'Original adapter configuration required')
    physical_states(rows, metadata, pins)
    import torch
    from safetensors import safe_open
    for rank, row in rows['update'].items():
        old = baseline['rows']['update'][rank]['diagnostic_gradients']
        with safe_open(old['path'], framework='pt', device='cpu') as left, safe_open(row['diagnostic_gradients']['path'], framework='pt', device='cpu') as right:
            require(set(left.keys()) == set(right.keys()), 'Actual gradient tensor keys differ')
            for key in left.keys(): require(torch.equal(left.get_tensor(key).view(torch.uint8), right.get_tensor(key).view(torch.uint8)), 'Actual named gradient bytes differ: ' + key)
    require(not torch.cuda.is_initialized() and not torch.distributed.is_initialized(), 'Saved verification must stay CPU-only')
    for path in (Path(__file__), A / 'unit.log', A / 'root_actual_live_resource_samples_v1.jsonl'): remember(path, pins)
    return {'kind': 'ROOT_actual_BASE_shared_host_cycle_qualification_v1', 'status': 'computed_from_closed_actual_inputs_only',
        'actual_BASE_full144_correctness_qualified': True, 'qualified_model_state': 'initial_BASE_seed7_reconstruction_only',
        'maximum_combined_tokens': 8767, 'maximum_action_tokens': 2032,
        'actual_completion': report['completion'], 'actual_report': {'path': str(A / 'candidate_cycle_result.json'), 'sha256': FIXED['candidate_cycle_result.json']},
        'natural_terminal': lease['actual_terminal'], 'lease_close': {'path': str(A / 'root_actual_exact_lease_closed_v1.json'), 'sha256': FIXED['root_actual_exact_lease_closed_v1.json']},
        'captured_input_cycle_half_elapsed_verified': report['half_elapsed_verified'], 'end_to_end_half_elapsed_verified': False,
        'observed_candidate_seconds': report['candidate_complete_elapsed_seconds_including_backing_creation'], 'observed_charged_fraction': report['charged_elapsed_fraction'],
        'actual_owned_memory_before_backing_release': report['actual_owned_memory_before_backing_release'],
        'full32768_shared_profile_qualified': False, 'nonzero_current_policy_qualified': False, 'production_admission': False,
        'real_campaign_optimizer_updates': 0, 'input_consumption': False, 'candidate_checkpoint_consumption': False,
        'real_campaign_iteration_counter_mutation': False, 'comparison_tolerance': None, 'CUDA_initialized': False,
        'verification_elapsed_seconds': (time.monotonic_ns() - began) / 1e9, 'source_and_raw_proofs': dict(sorted(pins.items()))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path)
    args = parser.parse_args(); result = verify()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as handle:
            json.dump(result, handle, indent=2, sort_keys=True); handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
        directory = os.open(args.output.parent, os.O_RDONLY)
        try: os.fsync(directory)
        finally: os.close(directory)
    print(json.dumps({key: result[key] for key in ('actual_BASE_full144_correctness_qualified',
        'captured_input_cycle_half_elapsed_verified', 'observed_candidate_seconds', 'CUDA_initialized')}))
