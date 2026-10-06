"""Exact base or independently byte-witnessed updated policy current head values."""
import hashlib
import re
from pathlib import Path

import native_current_head_verify_v2 as base
import native_current_head_adapter_capture_v1 as updated
import native_current_head_adapter_contract_v1 as contract


def verify_call(binding, case, http_spec):
    if binding['policy']['version'] == 'base':
        result = base.verify_call(binding, case, http_spec)
    else:
        result = verify_updated_call(binding, case, http_spec)
    return {**result, 'verified_policy': dict(binding['policy']), 'current_policy_identity_verified': True}


def verify_updated_call(binding, case, http_spec):
    base.capture.validate_binding(binding)
    source = base.source
    actor, policy = binding['acting'], binding['policy']
    artifact = Path(actor['artifact_root']).resolve()
    manifest = source.load(artifact / 'manifest.json')
    config = manifest['current_head_capture']
    source.require(policy == {'version': config['policy_version'], 'alias': config['policy_alias'],
        'checkpoint': config['policy_checkpoint']} and policy['version'] != 'base',
        'Exact updated current policy identifier required')
    export = contract.export_identity(manifest)
    http = source.checked(http_spec)
    request_bytes, response_bytes = http['request_body_utf8'].encode(), http['response_body_utf8'].encode()
    source.require(http['http_status'] == 200 and http['endpoint'] == actor['base_url'] + '/chat/completions'
        and hashlib.sha256(request_bytes).hexdigest() == http['request_body_sha256']
        and hashlib.sha256(response_bytes).hexdigest() == http['response_body_sha256'], 'Original updated HTTP changed')
    body, response = base.json.loads(request_bytes), base.json.loads(response_bytes)
    source.require(body['model'] == response['model'] == policy['alias'] and response['prompt_token_ids'] == case['prompt']
        and response['choices'][0]['token_ids'] == case['generated']
        and case['action_positions'] == list(range(len(case['prompt']), len(case['prompt']) + len(case['generated'])))
        and len(case['prompt']) + len(case['generated']) <= 32768, 'Whole original updated head P/T required')
    if 'native_join' in case:
        source.require(case['native_join']['raw_request_sha256'] == http['request_body_sha256']
            and case['native_join']['raw_response_sha256'] == http['response_body_sha256'], 'Original updated HTTP substituted')
    manifest_sha = source.sha(artifact / 'manifest.json')
    source.require(source.load(actor['owner_path']) == actor['original_service_owner']
        and source.sha(artifact / 'server_config.json') == actor['server_config_sha256']
        and source.load(artifact / 'parent_admission_v1.json')['manifest_sha256'] == manifest_sha
        and config['enabled'] is True and config['density_basis'] == updated.BASIS
        and config['single_update_only'] is True and config['combined_token_ceiling'] == 32768,
        'Actual updated head actor epoch changed')
    for path in (Path(updated.__file__).resolve(), Path(contract.__file__).resolve(),
        source.LAB / 'adapters/native_current_head_capture_v1.py',
        source.LAB / 'adapters/native_current_head_adapter_resident_v1.py',
        source.LAB / 'adapters/postupdate27_resident_hook_v1.py', Path(updated.ordinary.__file__).resolve(),
        source.ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/sample/sampler.py'):
        source.require(manifest['source_sha256'].get(str(path.relative_to(source.ROOT))) == source.sha(path),
            'Actual updated head/adapter witness source changed')
    invocation = actor['original_service_owner']['invocation_id']
    table, terminals = base.receipt_index(str(artifact), manifest_sha, invocation)
    terminal_path, terminal = terminals[response['id']]
    native = terminal['native_request_id']
    digest = hashlib.sha256(native.encode()).hexdigest()
    last = next(worker for worker in actor['workers'] if worker['pp_rank'] == 2)
    installed = source.load(artifact / 'imports' / f'current-head-{last["pid"]}.json')
    source.require(installed['pid'] == last['pid'] and installed['invocation_id'] == invocation
        and installed['manifest_sha256'] == manifest_sha and installed['density_basis'] == updated.BASIS
        and installed['source_sha256'] == manifest['source_sha256']
        and installed['policy_unchanged_single_update_required'] is True and installed['trace_replay_enabled'] is False,
        'Actual updated independent head install differs')
    paths = {prefix: [path for _, path in table.get((prefix, last['pid'], digest[:24]), [])]
        for prefix in ('worker', 'current-head-raw', 'current-head-worker')}
    workers, raw, committed = [list(map(source.load, paths[prefix])) for prefix in paths]
    joined = base.bind_captured_completion(steps=workers, terminal=terminal, request_body=body, response=response, http_status=200)
    source.require(joined['generated_token_ids'] == case['generated']
        and [worker['sampling_logprob'] for worker in workers] == case['server_scores'], 'Original updated behavior changed')
    current = base.verify_density_rows(case, workers, raw, committed)
    raw_by_name = {path.name: path for path in paths['current-head-raw']}
    for row in raw + committed:
        source.require(row['pid'] == last['pid'] and row['invocation_id'] == invocation
            and row['actor_manifest_sha256'] == manifest_sha and row['policy_version'] == policy['version']
            and row['policy_checkpoint'] == policy['checkpoint'] and row['base_checkpoint_sha256'] == contract.BASE_SHA,
            'Updated current head worker/policy epoch differs')
    for row in committed:
        source.require(source.sha(raw_by_name[row['raw_current_receipt']]) == row['raw_current_receipt_sha256'],
            'Updated committed/raw current link changed')
    proof = source.checkpoint_gate(binding['current_checkpoint_full_hash_and_identity'])
    links = []
    for worker in actor['workers']:
        rank, pid = worker['pp_rank'], worker['pid']
        paths_pp = [artifact / 'resident' / name for name in (
            f'resident-pp{rank}-{pid}.json', f'request-pp{rank}-{pid}-{digest}.json', f'post-request-pp{rank}-{pid}-{digest}.json')]
        r, a, b = [source.load(path) for path in paths_pp]
        nonce = base.activation_nonce(artifact, manifest, worker, invocation, r)
        identity, checkpoint = proof['current_file_identity'], r['checkpoint']
        common = {'schema_version': 1, 'pid': pid, 'pp_rank': rank, 'boot_id': nonce, 'invocation_id': invocation}
        active = {'native_request_id': native, 'policy_version': policy['version'], 'request_lora_id': 1,
            'request_lora_alias': policy['alias'], 'request_lora_path': export['path'],
            'prompt_sha256': raw[0]['prompt_sha256'], 'prompt_token_count': len(case['prompt'])}
        source.require(Path(worker['resident_path']) == paths_pp[0] and worker['resident_sha256'] == source.sha(paths_pp[0])
            and all(record.get(key) == value for record in (r, a, b) for key, value in common.items())
            and r['policy_version'] == 'base' and r['loaded_lora_adapter_ids'] == []
            and all(record.get(key) == value for record in (a, b) for key, value in active.items())
            and a['resident_receipt_sha256'] == b['resident_receipt_sha256'] == source.sha(paths_pp[0])
            and a['event'] == 'postupdate27_request_registered' and b['event'] == 'postupdate27_native_request_finished'
            and b['request_receipt_sha256'] == source.sha(paths_pp[1]) and b['selected_base_identity_unchanged'] is True
            and b['time_ns'] >= a['time_ns']
            and (checkpoint['device'], checkpoint['inode'], checkpoint['size_bytes'], checkpoint['mtime_ns'])
                == tuple(identity[key] for key in ('device', 'inode', 'size', 'mtime_ns'))
            and checkpoint['recorded_full_sha256'] == proof['sha256'], 'All3PP updated current base/adapter request differs')
        verify_adapter_finish(b, export)
        links.append({'pp_rank': rank, 'receipts': [{'path': str(path), 'sha256': source.sha(path)} for path in paths_pp]})
    contract.require_immutable_export(export)
    return {'current_native_logprobs': current, 'response_id': response['id'], 'action_positions': case['action_positions'],
        'density_basis': updated.BASIS, 'policy_unchanged_single_update_required': True,
        'forced_sampling_logprobs_used_as_current': False, 'original_behavior_scores_replaced': False,
        'strict_current_native_vs_behavior': source.parity(current, case['server_scores']),
        'native_terminal': {'path': str(terminal_path), 'sha256': source.sha(terminal_path)},
        'all3PP_selected_nonzero_adapter_receipts': links, 'shared_backbone_not_independent_full_policy_forward': True,
        'full_resident_adapter_equivalence_claim': False, 'full_resident_weights_byte_equivalence_claim': False}


def verify_adapter_finish(receipt, export):
    observed = receipt['adapter_identity']
    match = re.search(r'\.layers\.(\d+)\.self_attn\.qkv_proj$', receipt['resident_module_name'])
    base.source.require(match is not None, 'Actual selected adapter module identity required')
    layer = match.group(1)
    base.source.require(int(layer) // 20 == receipt['pp_rank'] and 0 <= int(layer) < 60,
        'Selected adapter slice must belong to its actual PP rank')
    names = {f'base_model.model.model.language_model.layers.{layer}.self_attn.{target}.lora_{letter}.weight'
        for target in ('q_proj', 'v_proj') for letter in ('A', 'B')}
    base.source.require(receipt['selected_resident_adapter_bytes_verified'] is True
        and receipt['actual_token_mapping_adapter_id'] == 1 and receipt['loaded_lora_adapter_ids'] == [1]
        and type(receipt['active_gpu_slot']) is int and receipt['active_gpu_slot'] >= 0
        and all(observed[key] == export[key] for key in ('path', 'policy_version', 'alias', 'rank', 'alpha',
            'adapter_tensor_sha256', 'adapter_file_sha256', 'files_sha256'))
        and len(receipt['selected_resident_adapter_tensors']) == 4
        and {row['source_name'] for row in receipt['selected_resident_adapter_tensors']} == names
        and all(row['byte_equal'] is True and row['B_scaling_folded'] == (2 if '.lora_B.' in row['source_name'] else None)
            and re.fullmatch('[0-9a-f]{64}', row['resident_sha256'])
            for row in receipt['selected_resident_adapter_tensors']), 'Actual selected nonzero adapter byte/mapping proof differs')
