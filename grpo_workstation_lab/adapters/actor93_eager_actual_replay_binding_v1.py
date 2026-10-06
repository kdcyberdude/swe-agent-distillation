"""Read-only join of two fresh eager requests; historical scores are never inputs."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import actual_actor_head_rows_binding_v1 as checks
import actor93_eager_head_observer_v1 as observer
import genuine_episode_world3_replay_v1 as cases
import live_sampler_binding_v2 as density
import real5_complete_capture_v2 as joining
from qatservicev92_witness import stable

ROOT, LAB = observer.ROOT, observer.LAB
ARTIFACT = LAB / 'experiments/ACTOR93EAGERDIAGV1'
UNIT = 'grpo-lab-actor93eagerdiagv1.service'
REQUESTS = (('actual_actor_fresh93_decode183_request_v1.json', 1302, 183),
            ('actual_actor_fresh93_segment13_decode8_request_v1.json', 12109, 8))
require, sha, linked = checks.require, checks.sha, checks.linked


def validate_capture(row, target, *, prompt, generated, scores, native, selected, config_sha):
    """Bind actual prefix/sample, including when historical prefix or target differs."""
    index = target['reference']['action_index']
    prefix = prompt + generated[:index]
    worker = selected['workers'][-1]
    require(row.get('kind') == 'actual_actor_hidden_head_row_capture_v1'
        and row.get('status') == 'actual_committed_actor_sample_captured'
        and row.get('fresh_actor_arithmetic') == 'eager_no_prefix_custom_ops_none_precision_casts_configured_true'
        and row.get('observer_config_sha256') == config_sha and row.get('label') == target['label']
        and row.get('native_request_id') == native and row.get('invocation_id') == selected['invocation_id']
        and row.get('worker_pid') == worker['pid'] and row.get('worker_start_ticks') == worker['start_ticks']
        and row.get('uuid') == worker['gpu_uuid'] and row.get('pp_rank') == 2
        and row.get('actual_prefix_ids') == prefix and row.get('prefix_ids_sha256') == observer.ids_sha(prefix)
        and row.get('prefix_tokens') == len(prefix) and row.get('query_position') == len(prefix)-1
        and row.get('request_prompt_sha256') == observer.ids_sha(prompt)
        and row.get('request_prompt_tokens') == len(prompt)
        and row.get('target_token_id') == target['target_token_id']
        and row.get('sampled_token_id') == generated[index] and row.get('sampled_raw_logprob') == scores[index]
        and abs(row.get('head_independent_sampled_logprob', float('inf'))-scores[index]) <= 2e-5
        and row.get('actual_head_input_dtype') == 'torch.bfloat16'
        and row.get('optimizer_admission') is False,
        'Fresh actor head/native/actual prefix/sample binding differs')
    # Historical equality is reported, never required for acceptance.
    require(row.get('historical_prefix_ids_sha256') == target['prefix_ids_sha256']
        and row.get('historical_prefix_equal') is (observer.ids_sha(prefix) == target['prefix_ids_sha256']),
        'Historical prefix observation is inconsistent')


def freeze(*, config_path, inputs_path, output):
    config_path = Path(config_path).resolve()
    config = cases.read_json(config_path)
    require(config.get('kind') == 'actual_actor_hidden_head_row_observer_config_v1'
        and config.get('unit') == UNIT and config.get('optimizer_admission') is False
        and Path(config['output_directory']).resolve() == ARTIFACT / 'head_row_observer'
        and len(config['targets']) == 3, 'Only fresh eager observer configuration admitted')
    source = dict(config['source_sha256'])
    def read(path):
        path = Path(path).resolve()
        require(ROOT in path.parents and path == Path(path).absolute(), 'Evidence outside repository')
        source[str(path.relative_to(ROOT))] = sha(path)
        return cases.read_json(path)
    specs = read(inputs_path)
    require(specs.get('kind') == 'actor93_eager_actual_HTTP_inputs_v1'
        and specs.get('root_authorized_read_only_join') is True
        and len(specs.get('requests', [])) == 2, 'Two root-selected actual HTTP requests required')
    joined = []
    service = None
    for index, (spec, (filename, prompt_count, cap)) in enumerate(zip(specs['requests'], REQUESTS)):
        http = read(spec['HTTP']); before = checks.selected(read(spec['selected_before']))
        after = checks.selected(read(spec['selected_after']))
        require(stable(before) == stable(after) and before['unit'] == UNIT
            and (service is None or stable(service) == stable(before)), 'Fresh original service continuity differs')
        service = before
        parsed = urlsplit(http['url'])
        require(http.get('method') == 'POST' and http.get('status') == 200
            and (parsed.scheme, parsed.hostname, parsed.port, parsed.path) ==
                ('http', '127.0.0.1', 8023, '/v1/chat/completions')
            and not parsed.query and not parsed.fragment and before.get('listener_owner_pids'), 'Actual loopback HTTP required')
        request, response = read(http['request_path']), read(http['raw_response_path'])
        require(sha(http['request_path']) == http['request_sha256']
            and sha(http['raw_response_path']) == http['raw_response_sha256'] and response == http['response']
            and request == read(LAB / 'reports' / filename)
            and all(http['original_owner'].get(k) == before.get(k) for k in
                ('unit', 'main_pid', 'main_start_ticks', 'invocation_id', 'control_group')), 'HTTP bytes/request/owner differ')
        terminals = [(path, cases.read_json(path)) for path in (ARTIFACT/'capture').glob('terminal-*.json')]
        terminals = [(path, row) for path, row in terminals if row.get('request_id') == response.get('id')]
        require(len(terminals) == 1, 'Fresh native terminal absent or duplicated')
        terminal_path, terminal = terminals[0]; read(terminal_path)
        native = terminal['native_request_id']; suffix = hashlib.sha256(native.encode()).hexdigest()
        require(terminal['pid'] in {p['pid'] for p in before['unit_processes']}, 'Terminal outside original service')
        last = before['workers'][-1]
        records = sorted([(p, cases.read_json(p)) for p in (ARTIFACT/'capture').glob(
            f"worker-{last['pid']}-{suffix[:24]}-*.json")], key=lambda pair: pair[1]['position'])
        steps = [read(path) for path, _ in records]
        prompt = response.get('prompt_token_ids')
        require(isinstance(prompt, list) and len(prompt) == prompt_count and len(steps) == cap
            and all(s['pid'] == last['pid'] and s['position'] == i
                and s['prompt_sha256'] == observer.ids_sha(prompt) and s['prompt_token_count'] == len(prompt)
                for i, s in enumerate(steps)), 'Complete fresh prompt/committed worker rows required')
        bound = density.bind_captured_completion(steps=steps, terminal=terminal,
            request_body=request, response=response, http_status=200)
        require(bound['sampled_token_count'] == cap and len(prompt)+cap <= 32768, 'Actual actions/context differ')
        generated, scores = bound['generated_token_ids'], bound['raw_model_logprobs']
        all_pp = []
        for worker in before['workers']:
            rank, pid = worker['pp_rank'], worker['pid']
            pre_path = ARTIFACT/'resident'/f'request-pp{rank}-{pid}-{suffix}.json'
            post_path = ARTIFACT/'resident'/f'post-request-pp{rank}-{pid}-{suffix}.json'
            pre, post = read(pre_path), read(post_path)
            common = {'pid': pid, 'pp_rank': rank, 'boot_id': worker['boot_id'],
                'invocation_id': before['invocation_id'], 'native_request_id': native, 'policy_version': 'base',
                'loaded_lora_adapter_ids': [], 'resident_receipt_sha256': worker['resident_sha256']}
            require(all(pre.get(k) == v and post.get(k) == v for k, v in common.items())
                and pre.get('event') == 'zero_adapter_request_registered' and pre.get('lora_request') is None
                and pre.get('prompt_sha256') == observer.ids_sha(prompt) and pre.get('prompt_token_count') == len(prompt)
                and post.get('event') == 'selected_base_unchanged_after_native_finish'
                and post.get('request_receipt_sha256') == sha(pre_path) and post.get('selected_base_identity_unchanged') is True
                and post.get('selected_tensors') == worker['selected_tensors'] and post.get('quant_samples') == worker['quant_samples']
                and type(pre.get('time_ns')) is int and type(post.get('time_ns')) is int and post['time_ns'] >= pre['time_ns'],
                'Fresh all-PP selected base/native request differs')
            all_pp.append({'pp_rank': rank, 'before': linked(pre_path), 'after': linked(post_path)})
        for pid, module in ((terminal['pid'], 'vllm.v1.engine.output_processor'),
                            (last['pid'], 'vllm.v1.worker.gpu.model_runner')):
            paths = list((ARTIFACT/'imports').glob(f'activate-{pid}-*.json'))
            require(len(paths) == 1, 'Activation witness absent'); activation = read(paths[0])
            paths = list((ARTIFACT/'imports').glob(f"import-{pid}-{activation['boot_id']}-{module.replace('.', '_')}.json"))
            require(len(paths) == 1, 'Import witness absent'); imported = read(paths[0])
            relative, old, new = joining.resident.PINNED[module]
            require(imported.get('event') == 'module_imported' and imported.get('module') == module
                and imported.get('staged_sha256') == new and imported.get('installed_sha256') == old
                and imported.get('module_file') == str(joining.resident.STAGED/relative)
                and imported.get('invocation_id') == before['invocation_id'], 'Actual staged import differs')
        import torch
        captures = []
        for target in config['targets']:
            if target['request_prompt_tokens'] != prompt_count: continue
            path = config_path.parent / f"{target['label']}_head.json"; row = read(path)
            validate_capture(row, target, prompt=prompt, generated=generated, scores=scores,
                native=native, selected=before, config_sha=sha(config_path))
            hidden_path = Path(row['hidden_row_path']); source[str(hidden_path.relative_to(ROOT))] = sha(hidden_path)
            require(hidden_path == config_path.parent/f"{target['label']}_hidden.pt"
                and sha(hidden_path) == row['hidden_row_sha256'], 'Fresh hidden artifact changed')
            hidden = torch.load(hidden_path, map_location='cpu', weights_only=True)
            require(hidden['kind'] == 'actual_actor_final_hidden_row_v1' and hidden['native_request_id'] == native
                and hidden['query_position'] == row['query_position'] and hidden['target_token_id'] == row['target_token_id']
                and hidden['hidden_row'].shape == (1, 5376) and hidden['hidden_row'].dtype == torch.bfloat16,
                'Fresh actor hidden header/tensor differs')
            arm = row['arming']; owner = read(arm['parent_owned']['path'])
            require(arm['root_authorized_once'] is True and arm['observer_config_sha256'] == sha(config_path)
                and arm['parent_owned']['sha256'] == sha(arm['parent_owned']['path'])
                and arm['invocation_id'] == before['invocation_id'] and all(owner.get(k) == before.get(k)
                    for k in ('unit', 'control_group', 'invocation_id', 'main_pid', 'main_start_ticks')), 'Root arming owner differs')
            captures.append({'action_index': target['reference']['action_index'], 'record': linked(path), 'hidden': linked(hidden_path)})
        joined.append({'case': {'segment_index': index, 'prompt': prompt, 'generated': generated,
            'action_positions': list(range(prompt_count, prompt_count+cap)), 'server_scores': scores,
            'native_request_id': native, 'external_request_id': bound['external_request_id'],
            'native_finish_reason': bound.get('finish_reason'), 'http_finish_reason': bound.get('http_finish_reason'),
            'stop_reason': bound.get('stop_reason')}, 'HTTP': linked(spec['HTTP']),
            'selected_before': linked(spec['selected_before']), 'selected_after': linked(spec['selected_after']),
            'binding': bound, 'all_pp': all_pp, 'captures': captures})
    require([len(row['captures']) for row in joined] == [2, 1]
        and len({row['case']['native_request_id'] for row in joined}) == 2, 'Three fresh head captures/two native IDs required')
    geometry = []
    for worker in service['workers']:
        path = ARTIFACT/'geometry_trace'/f"geometry-pp{worker['pp_rank']}-{worker['pid']}.jsonl"
        raw = path.read_text(); require(raw.endswith('\n'), 'Incomplete geometry line')
        rows = [json.loads(line) for line in raw.splitlines()]
        require(rows and len(rows) <= 4096, 'Bounded actual geometry required')
        for case in joined:
            matched = [row for row in rows if case['case']['native_request_id'] in row.get('req_ids', [])]
            require(matched and {row['kind'] for row in matched} ==
                {'actual_eager_batch_geometry_v1', 'actual_eager_selected_projection_M_v1'}
                and all(row['worker_pid'] == worker['pid'] and row['pp_rank'] == worker['pp_rank']
                    and row['uuid'] == worker['gpu_uuid'] and row['invocation_id'] == service['invocation_id']
                    and row['graph_mode'] == 'NONE' for row in matched), 'Actual native/PP eager geometry missing')
        geometry.append({'path': str(path), 'consumed_utf8_prefix': raw,
            'prefix_sha256': hashlib.sha256(raw.encode()).hexdigest(), 'rows': rows})
    for path in (config_path, Path(__file__).resolve(), Path(observer.__file__).resolve()):
        source[str(path.relative_to(ROOT))] = sha(path)
    for relative, value in source.items(): require(sha(ROOT/relative) == value, 'Evidence/source changed: '+relative)
    value = {'schema_version': 1, 'kind': 'actor93_eager_actual_replay_evidence_v1',
        'status': 'actual_fresh_HTTP_native_all_PP_head_geometry_bound', 'synthetic': False,
        'optimizer_admission': False, 'reward_or_K6_admission': False, 'config': linked(config_path),
        'inputs': linked(inputs_path), 'original_service': service, 'requests': joined, 'geometry': geometry,
        'source_sha256': source, 'historical_scores_used': False,
        'scope': 'Two freshly sampled eager/no-prefix neutral requests, all191actual actions. Historical targets only observational; no historical prefix enforcement or score substitution.'}
    with Path(output).open('x') as stream: json.dump(value, stream, sort_keys=True, allow_nan=False); stream.write('\n')
    return value


def validate(spec, pins):
    path = cases.pinned(spec['path'], pins); require(sha(path) == spec['sha256'], 'Fresh evidence changed')
    value = cases.read_json(path)
    require(value['kind'] == 'actor93_eager_actual_replay_evidence_v1' and value['synthetic'] is False
        and value['optimizer_admission'] is False and value['historical_scores_used'] is False, 'Fresh replay scope differs')
    for relative, digest in value['source_sha256'].items():
        require(pins.get(relative) == digest, 'Parent evidence source pin absent'); cases.pinned(ROOT/relative, pins)
    # Bind immutable direct/native/head data anew; permit only suffix appends to geometry.
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        rebound = freeze(config_path=value['config']['path'], inputs_path=value['inputs']['path'],
            output=Path(directory)/'rebound.json')
    for item in value['geometry']:
        raw = item['consumed_utf8_prefix']
        require(hashlib.sha256(raw.encode()).hexdigest() == item['prefix_sha256']
            and Path(item['path']).read_text().startswith(raw)
            and [json.loads(line) for line in raw.splitlines()] == item['rows'], 'Consumed geometry prefix changed')
    rebound['geometry'] = value['geometry']
    require(rebound == value, 'Fresh immutable request/head binding changed')
    return value, [row['case'] for row in value['requests']]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('config_path', 'inputs_path', 'output'): parser.add_argument('--'+name.replace('_', '-'), required=True)
    freeze(**vars(parser.parse_args()))
