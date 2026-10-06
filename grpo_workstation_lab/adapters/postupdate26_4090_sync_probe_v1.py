"""Root-dispatched neutral score probe with actual all-PP adapter joins."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from types import FunctionType
from urllib.request import Request, urlopen

import postupdate26_4090_actor_launcher_v1 as actor
import postupdate26_controls_v1 as controls
from real5_matched_cast_group_entry_v1 import owner_gate as _owner_gate
from vllm30_v2_capture_tap_v2 import bind_captured_completion
from postupdate26_resident_hook_v1 import save

UNIT = 'grpo-lab-postupdatesyncprobe26_4090v1.service'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def service_gate(manifest):
    expected = manifest['original_service_owner']
    live = dict(line.split('=', 1) for line in subprocess.check_output(
        ['systemctl', '--user', 'show', actor.UNIT, '-p', 'MainPID', '-p', 'InvocationID',
         '-p', 'ActiveState', '-p', 'ControlGroup'], text=True).splitlines())
    require(live.get('ActiveState') == 'active' and int(live['MainPID']) == expected['main_pid']
        and live['InvocationID'] == expected['invocation_id'] and live['ControlGroup'] == expected['control_group'],
        'original service process/invocation changed')
    processes = [expected, *manifest['workers']]
    for item in processes:
        path = Path('/proc') / str(item.get('main_pid', item.get('pid')))
        ticks = int((path / 'stat').read_text().rsplit(')', 1)[1].split()[19])
        require(ticks == item.get('main_start_ticks', item.get('start_ticks'))
            and expected['control_group'] in [row.split(':', 2)[-1]
                for row in (path / 'cgroup').read_text().splitlines()], 'original service worker identity changed')
    require(controls.sha(actor.ARTIFACT / 'server_config.json') == manifest['server_config_sha256'],
        'original server config changed')


def join(manifest, body, response):
    terminals = [(path, json.loads(path.read_text())) for path in (actor.ARTIFACT / 'capture').glob('terminal-*.json')]
    matches = [(path, row) for path, row in terminals if row.get('request_id') == response['id']]
    require(len(matches) == 1, 'one actual native terminal join required')
    terminal_path, terminal = matches[0]
    native = terminal['native_request_id']
    digest = hashlib.sha256(native.encode()).hexdigest()
    last = next(worker for worker in manifest['workers'] if worker['pp_rank'] == 2)
    paths = list((actor.ARTIFACT / 'capture').glob(f'worker-{last["pid"]}-{digest[:24]}-*.json'))
    steps = sorted((json.loads(path.read_text()) for path in paths), key=lambda row: row['position'])
    joined = bind_captured_completion(steps=steps, terminal=terminal, request_body=body,
        response=response, http_status=200)
    prompt = response['prompt_token_ids']
    prompt_sha = hashlib.sha256(json.dumps(prompt, separators=(',', ':')).encode()).hexdigest()
    require(len(prompt) + len(joined['generated_token_ids']) <= 32768, 'combined32k ceiling exceeded')
    expected_id = 0 if body['model'] == controls.MODEL else 1
    links = []
    for worker in manifest['workers']:
        rank, pid = worker['pp_rank'], worker['pid']
        pre = actor.ARTIFACT / 'resident' / f'request-pp{rank}-{pid}-{digest}.json'
        post = actor.ARTIFACT / 'resident' / f'post-request-pp{rank}-{pid}-{digest}.json'
        a, b = json.loads(pre.read_text()), json.loads(post.read_text())
        common = {'pid': pid, 'pp_rank': rank, 'native_request_id': native,
            'invocation_id': manifest['original_service_owner']['invocation_id'],
            'request_lora_id': expected_id, 'prompt_sha256': prompt_sha, 'prompt_token_count': len(prompt)}
        require(all(a.get(key) == value and b.get(key) == value for key, value in common.items())
            and b.get('request_receipt_sha256') == controls.sha(pre)
            and b.get('selected_base_identity_unchanged') is True
            and b.get('actual_token_mapping_adapter_id') == expected_id, 'all-PP native adapter/prompt join differs')
        if expected_id:
            require(b.get('selected_resident_adapter_bytes_verified') is True
                and b['adapter_identity']['adapter_tensor_sha256'] == manifest['adapter_tensor_sha256']
                and b.get('loaded_lora_adapter_ids') == [1], 'actual trained adapter bytes/load proof missing')
        links.append({'pp_rank': rank, 'before_path': str(pre), 'before_sha256': controls.sha(pre),
            'after_path': str(post), 'after_sha256': controls.sha(post)})
    return {'native': joined, 'all_pp': links, 'native_terminal_sha256': controls.sha(terminal_path)}


def run(path):
    manifest = json.loads(path.read_text())
    require(manifest.get('root_authorized_once') is True and path.parent.name == 'POSTUPDATESYNCPROBE26_4090V1'
        and manifest.get('base_url') == 'http://127.0.0.1:8027/v1', 'exact root probe admission required')
    for relative, digest in manifest['source_sha256'].items():
        require(controls.sha(controls.ROOT / relative) == digest, f'probe source changed: {relative}')
    export = controls.export_identity()
    actor.require_restored_export(export)
    require(export['adapter_tensor_sha256'] == manifest['adapter_tensor_sha256'], 'export/probe adapter differs')
    rows = []
    for ordinal, model in enumerate((controls.MODEL, controls.ALIAS, controls.MODEL, controls.ALIAS)):
        service_gate(manifest)
        body = {'model': model, 'messages': [{'role': 'user', 'content': 'Return only the integer 2.'}],
            'max_tokens': 8, 'temperature': 1, 'top_p': 1, 'top_k': 0, 'min_p': 0,
            'n': 1, 'stream': False, 'seed': 2026100216, 'logprobs': True, 'top_logprobs': 0,
            'presence_penalty': 0, 'frequency_penalty': 0, 'repetition_penalty': 1,
            'return_token_ids': True, 'return_tokens_as_token_ids': True, 'include_reasoning': True}
        request = Request(manifest['base_url'] + '/chat/completions',
            data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=120) as stream:
            response = json.load(stream)
        joined = join(manifest, body, response)
        row = {'ordinal': ordinal, 'model': model, 'request': body, 'response': response, 'joined': joined}
        save(path.parent / f'probe_{ordinal}.json', row)
        rows.append(row)
    summary = {'schema_version': 1, 'kind': 'postupdate26_actual_adapter_sync_probe_v1',
        'status': 'complete_all3PP_native_request_active_adapter_bytes_and_scores_verified',
        'adapter_tensor_sha256': export['adapter_tensor_sha256'], 'request_count': len(rows),
        'adapter_loaded_and_selected_on_all3PP_verified': True,
        'full_resident_adapter_equivalence_verified': False, 'quality_or_learning_gain_claim': False,
        'repeatability': {model: rows[a]['response']['choices'] == rows[b]['response']['choices']
            for model, a, b in ((controls.MODEL, 0, 2), (controls.ALIAS, 1, 3))},
        'base_vs_candidate_choices_equal': rows[0]['response']['choices'] == rows[1]['response']['choices'],
        'receipt_sha256': {f'probe_{i}.json': controls.sha(path.parent / f'probe_{i}.json') for i in range(4)}}
    save(path.parent / 'result.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    FunctionType(_owner_gate.__code__, {**_owner_gate.__globals__, 'UNIT': UNIT})(args.manifest.resolve().parent)
    print(json.dumps(run(args.manifest.resolve())), flush=True)
