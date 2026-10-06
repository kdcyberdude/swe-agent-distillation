"""Historical RESUMBASECYCLE1 baseline access; never a matched-pair qualification."""
import ast
import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys
import time

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import launch_BASE_cache_matched_cycle_parent_v2 as cycle

ARTIFACT = G / 'experiments/RESUMBASECYCLE1'
BASELINE = ARTIFACT / 'baseline'
FIXED = {
    'manifest.json': 'e141f1933bcf72ef4cbb16ac4800f47abcb5c4ca6c55a1cd965fe06a64ec1f6c',
    'parent_owned_v1.json': 'dc5725fbbc27fc309629fe5787f5f8717598be4d76a9d68c68db59d7a61363c2',
    'root_actual_failed_terminal_before_p2_serving_v1.json': '4fed43817cfdff9ff5b6a518ca909b030bf576bba68c1a3edd0453975b77f0e4',
    'matched_cycle_failure.json': '47be0b6c0a09d82e3f89e91bf94485496721e3f0abbaa4aed013266c2d6055c2',
    'baseline/arm_elapsed.json': '0b3429437636527abcbca543a002fa843863f6b5d2995b266f92c1997a8d2f42',
    'baseline/arm_completion_untimed.json': '4ff06736239961a405541adf623e6e92669fe77c33c43f175087662891779f49',
}
BOOT = '37c9f5d9-3899-4988-9d60-6212b10a184a'
INITIAL_ADAPTER = 'c9a9b7e3b36b4c7357ab0f578091f4cb02e9133b1fc26447611f92b6e72fede9'
UPDATED_ADAPTER = '0ff47aeb9a8f6986dd88ea114cda54a553fb2e475a64749a17a768ab3e5aed53'
BASELINE_PEAK = 53309960192
PLAN = G / 'reports/reuse_actual_matched_BASE_baseline_candidate_only_source_plan_v1.json'
PLAN_SHA = '15f45ff3620c44c6d09caf316b9d4c9785dc3a5722a74f35edecca1609edc520'
require = cycle.c.require


def stream_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _checked(path, digest):
    path = Path(path)
    require(stream_sha(path) == digest, 'Historical file SHA differs: ' + str(path))
    return json.loads(path.read_text())


def _link(path, pins):
    path = Path(path)
    return {'path': str(path), 'sha256': pins[str(path.relative_to(R))]}


def _single_arm_core():
    """Extract only the unchanged single-arm checks, never duplicate a pair."""
    tree = ast.parse(inspect.getsource(cycle.compare_completed))
    loops = [node for node in ast.walk(tree) if isinstance(node, ast.For)
        and isinstance(node.target, ast.Tuple)
        and ast.unparse(node.target) == '(arm, update)']
    require(len(loops) == 1 and ast.unparse(loops[0].iter) == '((baseline, left), (candidate, right))',
        'Original single-arm verifier boundary changed')
    function = ast.parse('def verify(baseline):\n for rank in map(str, range(6)):\n  arm = baseline\n  update = baseline["rows"]["update"][rank]\n').body[0]
    function.body[0].body.extend(copy.deepcopy(loops[0].body))
    namespace = dict(cycle.compare_completed.__globals__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
        str(Path(__file__)), 'exec'), namespace)
    return namespace['verify']


_original_single_arm_checks = _single_arm_core()


def _require_terminal(terminal, owner, failure):
    require(terminal['kind'] == 'ROOT_actual_BASE_combined_cycle_failed_terminal_v1'
        and terminal['status'] == 'failed_before_candidate_step_no_BASE_combined_qualification'
        and terminal['original_owner'] == owner
        and terminal['all_original18_worker_epochs_gone'] is True
        and terminal['selected_GPU_apps_absent'] is True
        and terminal['candidate_optimizer_steps'] == 0
        and terminal['candidate_export_or_fresh_resume'] is False
        and terminal['BASE_combined_profile_qualified'] is False
        and terminal['real_campaign_optimizer_updates_advanced'] == 0
        and terminal['service_actions'] == 0
        and terminal['matched_failure'] == {'path': str(ARTIFACT / 'matched_cycle_failure.json'),
            'sha256': FIXED['matched_cycle_failure.json']}, 'Exact later-candidate failed terminal required')
    systemd = terminal['actual_terminal_systemd']
    require(systemd['ActiveState'] == systemd['SubState'] == 'failed'
        and systemd['Result'] == 'exit-code' and systemd['ExecMainStatus'] == '1'
        and systemd['MainPID'] == '0' and systemd['ControlGroup'] == ''
        and systemd['InvocationID'] == owner['invocation_id'], 'Natural original owner terminal differs')
    require(failure['kind'] == cycle.RECEIPT_KIND and failure['status'] == 'failure'
        and failure['actual_completed_arms'] == ['baseline'] and failure['production_admission'] is False
        and failure['input_consumption'] is False
        and failure['error'].endswith('RuntimeError: Actual whole_cpu_cache_short_local_head8/update child failure; preserved without retry\n'),
        'Preserved pair failure must identify the later candidate, not the baseline')


def _require_timing(timed, completion, owner):
    require(all(timed.get(key) == value for key, value in completion.items())
        and timed['arm'] == 'baseline'
        and timed['status'] == 'actual_training_update_export_fresh6_restore_complete'
        and timed['complete_arm_elapsed_seconds'] == 7743.94272846
        and timed['shared_qualification_setup_seconds'] == 1.694644623
        and timed['complete_arm_elapsed_seconds'] == (timed['end_monotonic_ns'] - timed['start_monotonic_ns']) / 1e9
        and timed['elapsed_charging_shared_setup_once'] == timed['complete_arm_elapsed_seconds'] + timed['shared_qualification_setup_seconds']
        and all(math.isfinite(value) and value > 0 for value in timed['phase_process_seconds'].values())
        and set(timed['phase_process_seconds']) == {'update_process_seconds', 'restore_process_seconds'}, 'Original observed baseline timing differs')
    memory = timed['actual_memory']
    require(memory['peak_bytes'] == BASELINE_PEAK and memory['max_bytes'] == 192 * 2**30
        and memory['cgroup'] == str(Path('/sys/fs/cgroup') / owner['control_group'].lstrip('/')),
        'Saved owner-live baseline closure peak required; final paired peak is different')


def _verify_gradients(record):
    import torch
    from safetensors import safe_open
    require(record['candidate_gradients_before_clipping'] is True and record['comparison_tolerance'] is None,
        'Original unclipped zero-tolerance gradients required')
    rows = record['named_local_gradients']
    require(len(rows) == 220 and len({row['parameter_name'] for row in rows}) == 220
        and [row['optimizer_state_id'] for row in rows] == list(range(220)), 'All220 original named gradients required')
    with safe_open(str(record['path']), framework='pt', device='cpu') as payload:
        require(set(payload.keys()) == {row['parameter_name'] + suffix for row in rows
            for suffix in ('.local_fp32', '.local_bf16')}, 'Saved named gradient keys differ')
        for row in rows:
            name = row['parameter_name']
            fp32, bf16 = payload.get_tensor(name + '.local_fp32'), payload.get_tensor(name + '.local_bf16')
            require(row['original_gradient_dtype'] == 'torch.bfloat16' and row['bf16_view_is_cast'] is False
                and row['placements'] == ['S(0)'] and list(fp32.shape) == list(bf16.shape) == row['local_shape']
                and fp32.dtype == torch.float32 and bf16.dtype == torch.bfloat16
                and bool(torch.isfinite(fp32).all()) and bool(torch.isfinite(bf16).all())
                and torch.equal(fp32.view(torch.uint8), bf16.float().view(torch.uint8)),
                'Actual saved BF16/FP32 gradient view differs: ' + name)


def _verify_physical_states(rows, metadata, pins):
    import torch
    from safetensors import safe_open
    sys.path.insert(0, str(G / 'adapters'))
    from k6_restore_only_v1 import state_summary
    # Updated optimizer files contain DTensor/DeviceMesh pickles. Hash their
    # physical bytes and bind their actual GPU canonical summaries + fresh restore;
    # never unpickle them or initialize distributed/CUDA in this historical reader.
    for rank, update in rows['update'].items():
        initial = update['initial_state']
        require(initial == _checked(BASELINE / 'update' / f'initial-rank{rank}.json',
            pins[str((BASELINE / 'update' / f'initial-rank{rank}.json').relative_to(R))])
            and initial['adapter_sha256'] == INITIAL_ADAPTER
            and initial['independent_fresh_seed7_initialization'] is True
            and initial['baseline_initial_state_copy_verified'] is False
            and initial['optimizer_state']['tensor_count'] == 0 and initial['optimizer_state']['optimizer_step_values'] == [],
            'Genuine reconstructed initial adapter/empty AdamW required')
        require(metadata['rank_state_sha256'][rank] == update['rank_state_sha256']
            and set(update['rank_state_sha256']) == set(initial['rank_state_sha256']) == {'optimizer', 'rng'},
            'Actual six saved state links differ')
        for name, summary in (('optimizer', 'optimizer_state'), ('rng', 'CPU_CUDA_RNG')):
            old_path = BASELINE / 'update/initial_state' / f'{name}-rank{rank}.pt'
            new_path = BASELINE / 'updated' / f'{name}-rank{rank}.pt'
            require(pins[str(old_path.relative_to(R))] == initial['rank_state_sha256'][name]
                and pins[str(new_path.relative_to(R))] == update['rank_state_sha256'][name], 'Physical saved state SHA differs')
            require(state_summary(torch.load(old_path, map_location='cpu', weights_only=True)) == initial[summary],
                'Initial physical empty AdamW/RNG canonical summary differs')
            if name == 'rng':
                require(state_summary(torch.load(new_path, map_location='cpu', weights_only=True)) == update[summary]
                    and initial[summary] == update[summary], 'Physical CPU/CUDA RNG changed')
        _verify_gradients(update['diagnostic_gradients'])
    adapter = BASELINE / 'updated/adapter_model.safetensors'
    digest = hashlib.sha256()
    with safe_open(str(adapter), framework='pt', device='cpu') as payload:
        require(len(payload.keys()) == 220, 'Full original exported LoRA tensor set required')
        for name in sorted(payload.keys()):
            value = payload.get_tensor(name)
            require(value.dtype == torch.bfloat16 and bool(torch.isfinite(value).all()), 'Finite BF16 adapter required')
            digest.update(name.encode()); digest.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    require(digest.hexdigest() == UPDATED_ADAPTER, 'Actual exported adapter tensor checksum differs')


def verify_baseline():
    """Return original closed baseline rows/paths. New candidate validation costs are charged separately."""
    began = time.monotonic_ns()
    _checked(PLAN, PLAN_SHA)
    fixed = {name: _checked(ARTIFACT / name, digest) for name, digest in FIXED.items()}
    manifest, owner = fixed['manifest.json'], fixed['parent_owned_v1.json']
    timed, completion = fixed['baseline/arm_elapsed.json'], fixed['baseline/arm_completion_untimed.json']
    terminal = fixed['root_actual_failed_terminal_before_p2_serving_v1.json']
    require(Path('/proc/sys/kernel/random/boot_id').read_text().strip() == BOOT
        and manifest['kind'] == cycle.KIND and manifest['id'] == 'RESUMBASECYCLE1'
        and Path(manifest['resource_request']['artifact_root']) == ARTIFACT
        and manifest['unit'] == owner['unit'] == 'grpo-lab-resumbasecycle1.service'
        and manifest['diagnostic_runtime_profile'] == cycle.PROFILE
        and manifest['source_sha256'][str((G / 'orchestration/launch_BASE_cache_matched_cycle_parent_v2.py').relative_to(R))]
            == '5b31f92afc67b89b24db290516d191f026b6c5358546e423d51686ca2afb0cf5',
        'Exact current-boot historical manifest/V2 reader required')
    cycle.review_gate(manifest['diagnostic_source_review'], manifest['diagnostic_source_packet_sha256'])
    cycle.frozen.control_gate.verify(manifest['resolved_control_verdict'])
    _require_terminal(terminal, owner, fixed['matched_cycle_failure.json'])
    _require_timing(timed, completion, owner)
    pins = {**manifest['source_sha256'], **timed['source_and_raw_proofs'],
        **{str((ARTIFACT / name).relative_to(R)): digest for name, digest in FIXED.items()},
        str(PLAN.relative_to(R)): PLAN_SHA}
    require(len(timed['source_and_raw_proofs']) == 78
        and all(str((BASELINE).relative_to(R)) + '/' in path for path in timed['source_and_raw_proofs']),
        'Exact original78 baseline-only raw closure required')
    for relative, digest in pins.items():
        path = (R / relative).resolve()
        require(path.is_relative_to(R) and not (path.name.startswith('model') and path.suffix == '.safetensors'),
            'Historical reader does not rehash base-model payloads')
        require(stream_sha(path) == digest, 'Historical source/raw SHA differs: ' + relative)
    inventory = json.loads((G / 'inventory/hardware.json').read_text())['gpus']
    rows, all_epochs = {}, set()
    terminal_started = {entry['path']: entry['sha256'] for entry in terminal['started_worker_receipts']}
    for phase in ('update', 'restore'):
        spec = timed['phases'][phase]; path = BASELINE / (phase + '_closed.json')
        require(spec == _link(path, pins), 'Original successful phase closure link differs')
        closed = _checked(path, spec['sha256'])
        require(closed['arm'] == 'baseline' and closed['phase'] == phase
            and closed['all6_passed'] is True and closed['torchrun_exit_code'] == 0
            and closed['manifest_sha256'] == FIXED['manifest.json'] and closed['invocation_id'] == owner['invocation_id'],
            'Original baseline phase did not close successfully')
        rows[phase], links = cycle.require_phase_rows(manifest, owner, 'baseline', phase, BASELINE / phase)
        require(links == closed['rank_results'], 'Actual closed all6 rank links differ')
        for rank, row in rows[phase].items():
            gpu = next(item for item in inventory if item['index'] == int(rank))
            require(row['cuda_local_rank'] == int(rank) and row['uuid'] == gpu['uuid'] and row['pci_bus_id'] == gpu['pci_bus_id']
                and row['candidate_checkpoint_consumption'] is False, 'Original rank/physical UUID identity differs')
            epoch = row['worker_pid'], row['worker_start_ticks']
            require(epoch not in all_epochs, 'Update and fresh restore must use12 distinct epochs'); all_epochs.add(epoch)
            start_path = BASELINE / phase / f'rank_{rank}_started.json'
            require(terminal_started.get(str(start_path)) == pins[str(start_path.relative_to(R))], 'Terminal must bind every baseline started receipt')
            started = _checked(start_path, terminal_started[str(start_path)])
            for key in ('rank', 'arm', 'phase', 'worker_pid', 'worker_start_ticks', 'invocation_id', 'worker_cgroup',
                'uuid', 'pci_bus_id', 'cuda_local_rank', 'manifest_sha256', 'source_sha256', 'diagnostic_runtime_profile'):
                require(started[key] == row[key], 'Started/raw original epoch differs: ' + key)
            require(started['optimizer_steps'] == 0, 'Started phase must precede any optimizer step')
            if phase == 'update':
                backward_path = BASELINE / phase / f'backward-rank{rank}.json'
                saved = _checked(backward_path, pins[str(backward_path.relative_to(R))])
                require(all(saved[key] == row[key] for key in saved if key != 'optimizer_steps')
                    and saved['optimizer_steps'] == 0, 'Actual pre-step backward receipt differs')
                require(row['comparison_before_step'] is None and row['adapter_sha256'] == UPDATED_ADAPTER
                    and row['cache_closed_before_step']['CPU_limit_bytes'] == 306561024
                    and row['cache_closed_before_step']['CPU_cache_entries'] == row['cache_closed_before_step']['GPU_cache_entries'] == 0,
                    'Historical baseline must retain original V8/rolling storage before step')
            else:
                require(row['input_tokens'] == 1561 and row['sampled_actions'] == 259
                    and len(row['sampled_action_scores']) == 259
                    and all(math.isfinite(value) for value in row['sampled_action_scores'])
                    and row['frozen_base_sentinels_unchanged'] is True
                    and row['custom_forward_native_actor_parity_claim'] is False,
                    'Original fresh6 complete segment scores/frozen state required')
    _original_single_arm_checks({'rows': rows})
    export = BASELINE / 'updated'
    metadata = _checked(export / 'diagnostic_state.json', pins[str((export / 'diagnostic_state.json').relative_to(R))])
    adapter_manifest = _checked(export / 'adapter_manifest.json', pins[str((export / 'adapter_manifest.json').relative_to(R))])
    require(metadata['kind'] == 'BASE_cache_matched_cycle_diagnostic_state_v1'
        and metadata['arm'] == 'baseline' and metadata['diagnostic_optimizer_updates'] == 1
        and metadata['source_sha256'] == manifest['source_sha256'] and metadata['diagnostic_runtime_profile'] == cycle.PROFILE
        and metadata['manifest_sha256'] == FIXED['manifest.json'] and metadata['invocation_id'] == owner['invocation_id']
        and metadata['adapter_sha256'] == adapter_manifest['tensor_sha256'] == UPDATED_ADAPTER
        and adapter_manifest['safetensors_file_sha256'] == pins[str((export / 'adapter_model.safetensors').relative_to(R))]
        and metadata['production_admission'] is False and metadata['input_consumption'] is False
        and metadata['candidate_checkpoint_consumption'] is False
        and metadata['initial_adapter_sha256'] == INITIAL_ADAPTER
        and not {'contract', 'policy_version', 'updates_completed', 'applied_prepared_sha256'}.intersection(metadata)
        and set(metadata['rank_state_sha256']) == {str(rank) for rank in range(6)}, 'Original isolated diagnostic export required')
    _verify_physical_states(rows, metadata, pins)
    state = json.loads((G / 'orchestration/state.json').read_text())
    leases = [entry for entry in state['leases'] if entry['id'] == 'RESUMBASECYCLE1']
    require(len(leases) == 1 and leases[0]['ended'] is True and leases[0]['state_at_launch'] == 'ended'
        and leases[0]['unit'] == owner['unit'] and leases[0]['main_pid_at_launch'] == str(owner['main_pid'])
        and leases[0]['artifact_root'] == str(ARTIFACT)
        and leases[0]['terminal_proof'] == str(ARTIFACT / 'root_actual_failed_terminal_before_p2_serving_v1.json')
        and leases[0]['terminal_proof_sha256'] == FIXED['root_actual_failed_terminal_before_p2_serving_v1.json'],
        'Exact original failed owner lease must be closed; live registry is not an immutable source pin')
    import torch
    require(not torch.cuda.is_initialized() and not torch.distributed.is_initialized(), 'Historical verification must stay CPU/non-distributed')
    return {'kind': 'historical_closed_BASE_baseline_access_v1', 'historical_only': True,
        'manifest': manifest, 'owner': owner, 'rows': rows, 'source_and_raw_proofs': pins,
        'original_paths': {name: str(ARTIFACT / name) for name in FIXED},
        'observed_baseline_arm_elapsed_seconds': timed['complete_arm_elapsed_seconds'],
        'observed_old_shared_setup_seconds': timed['shared_qualification_setup_seconds'],
        'saved_baseline_owner_live_peak_bytes': BASELINE_PEAK,
        'eventual_failed_pair_peak_bytes': int(terminal['actual_terminal_systemd']['MemoryPeak']),
        'baseline_peak_is_fresh_candidate_capacity': False, 'matched_pair_pass': False,
        'original_pair_failure_preserved': True, 'production_admission': False,
        'updated_AdamW_validation': 'physical_file_SHA_and_actual_GPU_canonical_summary_and_successful_fresh6_restore; not_CPU_DTENSOR_decode',
        'validation_elapsed_seconds_charge_to_future_candidate': (time.monotonic_ns() - began) / 1e9,
        'CUDA_initialized': False}


def historical_phase_record(verified, phase, rank):
    """An explicit old-owner accessor, independent of a new candidate's environment."""
    require(verified['kind'] == 'historical_closed_BASE_baseline_access_v1' and verified['historical_only'] is True
        and phase in ('update', 'restore') and rank in range(6), 'Validated historical baseline accessor required')
    require(verified['owner'] == _checked(ARTIFACT / 'parent_owned_v1.json', FIXED['parent_owned_v1.json'])
        and verified['manifest'] == _checked(ARTIFACT / 'manifest.json', FIXED['manifest.json']),
        'Historical accessor must retain the original owner and manifest')
    path = BASELINE / phase / f'rank_{rank}_result.json'
    digest = _checked(BASELINE / 'arm_elapsed.json', FIXED['baseline/arm_elapsed.json'])['source_and_raw_proofs'][str(path.relative_to(R))]
    require(verified['source_and_raw_proofs'][str(path.relative_to(R))] == digest, 'Original historical raw SHA required')
    row = _checked(path, digest)
    require(row == verified['rows'][phase][str(rank)], 'Historical raw row changed after validation')
    return row
