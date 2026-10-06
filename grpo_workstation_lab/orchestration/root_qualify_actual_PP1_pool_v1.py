"""Qualify each actual pool owner using one ordinary, preserved native request."""
import concurrent.futures
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path.insert(0, str(LAB / 'adapters'))
import qatservicev90_eval_parent_support_v1 as owned
import native_current_policy_geometry_dispatch_v1 as dispatch
import single5090_native_policy_geometry_v1 as geometry
import PP1_three_actor_binding_v1 as pool

def load(path):
    return json.loads(path.read_text())

def spec(path):
    return {'path': str(path), 'sha256': owned.sha(path)}

def scope(identity, port):
    artifact = LAB / 'experiments' / identity
    manifest = load(artifact / 'manifest.json')
    owner = load(artifact / 'parent_owned_v1.json')
    current = owned.identity(owned.Ops(), owner['unit'], owner['allowed_cmdlines'],
        invocation=owner['invocation_id'])
    assert all(current[k] == owner[k] for k in
        ('unit', 'invocation_id', 'main_pid', 'main_start_ticks', 'control_group'))
    residents = sorted((artifact / 'resident').glob('resident-pp*.json'),
        key=lambda path: load(path)['pp_rank'])
    assert len(residents) == len(manifest['resource_request']['physical_gpu_indices'])
    workers = []
    for path in residents:
        row = load(path); pid, rank, nonce = row['pid'], row['pp_rank'], row['boot_id']
        assert pid in owned.Ops().cgroup_pids(owner['control_group'])
        activation = artifact / 'imports' / f'activate-{pid}-{nonce}.json'
        workers.append({'pid': pid, 'pp_rank': rank, 'start_ticks': owned.Ops().start_ticks(pid),
            'physical_gpu_index': manifest['resource_request']['physical_gpu_indices'][rank],
            'gpu_uuid': manifest['resource_request']['gpu_uuids'][rank],
            'resident_path': str(path), 'resident_sha256': owned.sha(path),
            'activation_nonce': nonce, 'activation_receipt': spec(activation)})
    return {'artifact_root': str(artifact), 'base_url': f'http://127.0.0.1:{port}/v1',
        'native_capture_required': True, 'original_service_owner': owner,
        'owner_path': str(artifact / 'parent_owned_v1.json'), 'unit': owner['unit'],
        'server_config_sha256': owned.sha(artifact / 'server_config.json'), 'workers': workers}

def qualify(identity, port, seed):
    artifact = LAB / 'experiments' / identity
    binding = copy.deepcopy(load(LAB / 'orchestration/native_p1_actual_qualified_binding_v1.json'))
    binding.pop('updated_policy_current_head_qualification')
    binding.update(schema_version=2, native_policy_geometry=copy.deepcopy(geometry.GEOMETRY),
        acting=scope(identity, port), summary=scope('RESUMFROZENP2', 8040))
    dispatch.validate_binding(binding)
    http_path = artifact / 'root_actual_updated_warm_HTTP_v1.json'
    case_path = artifact / 'root_actual_updated_warm_case_v1.json'
    if not http_path.exists():
        old = load(LAB / 'experiments/RESUMHEADUPDATEDP1/root_actual_updated_warm_HTTP_v2.json')
        body = json.loads(old['request_body_utf8']); body['seed'] = seed
        raw = json.dumps(body, separators=(',', ':'), allow_nan=False).encode()
        endpoint = binding['acting']['base_url'] + '/chat/completions'
        request = urllib.request.Request(endpoint, data=raw, headers={'Content-Type': 'application/json'})
        start = time.monotonic()
        with urllib.request.urlopen(request, timeout=90) as response:
            status, response_raw = response.status, response.read(8 * 1024 * 1024 + 1)
        assert len(response_raw) <= 8 * 1024 * 1024
        owned.create(http_path, {'kind': 'actual_PP1_native_p1_ordinary_warm_HTTP_v1',
            'UTC': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.monotonic()-start,
            'endpoint': endpoint, 'http_status': status, 'forced_logprobs': False, 'trace_replay': False,
            'request_body_utf8': raw.decode(), 'response_body_utf8': response_raw.decode(),
            'request_body_sha256': hashlib.sha256(raw).hexdigest(),
            'response_body_sha256': hashlib.sha256(response_raw).hexdigest()})
    http = load(http_path); response = json.loads(http['response_body_utf8'])
    prompt, generated = response['prompt_token_ids'], response['choices'][0]['token_ids']
    case = {'prompt': prompt, 'generated': generated,
        'action_positions': list(range(len(prompt), len(prompt)+len(generated))),
        'server_scores': [row['logprob'] for row in response['choices'][0]['logprobs']['content']]}
    if not case_path.exists(): owned.create(case_path, case)
    assert load(case_path) == case
    time.sleep(1)
    result = dispatch.verify_call(binding, case, spec(http_path))
    owned.create(artifact / 'root_actual_updated_warm_verification_v1.json', result)
    binding['updated_policy_current_head_qualification'] = {'case': spec(case_path), 'http': spec(http_path)}
    path = artifact / 'root_actual_qualified_PP1_binding_v1.json'
    owned.create(path, binding)
    print(json.dumps({'id': identity, 'status': 'actual_PP1_native_updated_qualification_pass',
        'actions': len(generated), 'strict': result['strict_current_native_vs_behavior'],
        'binding': spec(path)}), flush=True)
    return binding

if __name__ == '__main__':
    indices = sys.argv[1:] or ['A', 'B', 'C']
    assert all(index in ('A', 'B', 'C') for index in indices) and len(set(indices)) == len(indices)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(qualify, 'RESUMHEADPP1P1'+index,
            8050+('A','B','C').index(index), 2026100550+('A','B','C').index(index)) for index in indices]
        bindings = [future.result() for future in futures]
    if indices == ['A', 'B', 'C']:
        bundle = {'schema_version': 3, 'kind': pool.KIND, 'root_authorized_once': True,
            'attempt_actor_indices': pool.ASSIGNMENT, 'actors': bindings}
        pool.validate_bundle(bundle)
        owned.create(LAB / 'orchestration/native_p1_actual_qualified_PP1_pool_v1.json', bundle)
