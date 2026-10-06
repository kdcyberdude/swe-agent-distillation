"""Freeze and join the first actual actor93 call while collection continues."""
import argparse
import hashlib
import json
from pathlib import Path

import real5_matched_cast_group_entry_v1 as collector
import real5_complete_capture_v2 as joining
import genuine_episode_world3_replay_v1 as cases

ROOT, LAB = collector.launcher.ROOT, collector.LAB
require = collector.require
sha = collector.controller.prior.sha256


def complete_prefix_rows(path):
    # Concurrent append may leave the last line incomplete. Earlier complete
    # lines are copied into a new immutable evidence file, never overwritten.
    lines = Path(path).read_bytes().splitlines(keepends=True)
    return [(json.loads(line), line.decode()) for line in lines if line.endswith(b'\n')]


def validate_evidence(spec, pins):
    path = cases.pinned(spec['path'], pins)
    require(sha(path) == spec['sha256'], 'immutable first-call evidence changed')
    cases.pinned(__file__, pins)
    evidence = json.loads(path.read_text())
    expected = {'schema_version': 1, 'kind': 'real5_matched_cast_first_call_evidence_v1',
        'origin': 'actual_actor93_collector_complete_call', 'synthetic': False,
        'task_number': 5, 'instance_id': 'fastapi_14301', 'attempt_index': 0, 'seed': 2026092900,
        'actor_arithmetic_candidate': 'QATSERVICEV93_emulate_precision_casts_true',
        'complete_episode_reward_verified': False, 'genuine_K6_group_qualified': False,
        'numerical_actor_qualification': False, 'optimizer_admission': False}
    require(all(evidence.get(key) == value for key, value in expected.items()), 'first-call diagnostic scope differs')
    for relative, digest in evidence['source_sha256'].items():
        require(pins.get(relative) == digest, 'first-call source missing from root manifest')
        cases.pinned(ROOT / relative, pins)
    for link in cases.joined_links(evidence['join']):
        require(evidence['source_sha256'].get(str(Path(link['path']).relative_to(ROOT))) == link['sha256'],
            'joined first-call link outside immutable source coverage')
    selected_link = evidence['selected_admission_snapshot']
    require(sha(cases.pinned(selected_link['path'], pins)) == selected_link['sha256'], 'selected actor snapshot differs')
    selected = json.loads(Path(selected_link['path']).read_text())
    require(selected_link['path'] == str(LAB / 'experiments' / collector.EXPERIMENT / 'collector_admission_service_snapshot_v1.json')
        and all(selected['selected'].get('control_group' if key == 'cgroup' else key)
            == selected['observed_live'].get(key) == value
            for key, value in evidence['original_service_owner'].items())
        and selected['observed_live'].get('unit') == collector.launcher.UNIT, 'first-call actor93 selected owner differs')
    run_dir = LAB / 'experiments' / collector.EXPERIMENT / 'group/attempt_00_seed_2026092900'
    names = {'training_calls.jsonl': 'call', 'actual_http_calls.jsonl': 'http',
        'context_requests.jsonl': 'context', 'actual_tokenizer_calls_v2.jsonl': 'tokenizer'}
    consumed = evidence['consumed_complete_jsonl_rows']
    require(len(consumed) == 4 and {Path(row['path']).name for row in consumed} == set(names),
        'complete first-call serialized row coverage differs')
    for row in consumed:
        require(Path(row['path']).parent == run_dir
            and hashlib.sha256(row['line_utf8'].encode()).hexdigest() == row['line_sha256']
            and json.loads(row['line_utf8']) == evidence[names[Path(row['path']).name]]
            and row['line_utf8'] in [line for _, line in complete_prefix_rows(row['path'])],
            'copied first-call serialized source row differs')
    call = evidence['call']
    require(call.get('segment_index') == 0 and call.get('checkpoint_id') == evidence['captured_actor_checkpoint_revision']
        and call.get('rollout_id') == evidence['rollout_id'], 'first-call segment or captured checkpoint differs')
    case = cases.segment_case(call, evidence['join'], rollout_id=evidence['rollout_id'], seed=2026092900,
        checkpoint=evidence['captured_actor_checkpoint_revision'], task_id='fastapi_14301')
    require(case == evidence['case'], 'stored first-call numerical case changed')
    return evidence, case


def freeze(parent_path, output):
    parent_path, output = Path(parent_path).resolve(), Path(output).resolve()
    directory = LAB / 'experiments' / collector.EXPERIMENT
    parent = json.loads(parent_path.read_text())
    require(parent_path == directory / 'capture_parent_manifest_v1.json'
        and LAB / 'experiments' in output.parents and not output.exists()
        and parent.get('root_launch_authorized') is True and parent.get('optimizer_admission') is False
        and parent.get('requires_entirely_fresh_group') is True
        and parent.get('actor_arithmetic_candidate') == 'QATSERVICEV93_emulate_precision_casts_true',
        'actual fresh actor93 collector admission and new output directory required')
    for relative, digest in parent['source_sha256'].items():
        require(sha(LAB / relative) == digest, 'collector source drift')
    artifact = collector.launcher.ARTIFACT
    snapshot_path = directory / 'collector_admission_service_snapshot_v1.json'
    snapshot = json.loads(snapshot_path.read_text())
    live, selected = snapshot['observed_live'], snapshot['selected']
    require(all(live.get(key) == selected.get('control_group' if key == 'cgroup' else key) == value
        for key, value in parent['original_service_owner'].items())
        and live.get('unit') == parent.get('service_unit') == collector.launcher.UNIT,
        'first call selected actor differs from root93 original owner')
    run_dir = Path(parent['group_dir']) / 'attempt_00_seed_2026092900'
    call, call_line = complete_prefix_rows(run_dir / 'training_calls.jsonl')[0]
    require(call.get('segment_index') == 0 and call.get('sampling', {}).get('seed') == collector.controller.SEEDS[0],
        'first fresh learning segment and seed required')
    http_matches = [(row, line) for row, line in complete_prefix_rows(run_dir / 'actual_http_calls.jsonl')
        if json.loads(row.get('response_body_utf8', '{}')).get('id') == call['response']['id']]
    require(len(http_matches) == 1, 'first call HTTP response join missing or duplicated')
    http, http_line = http_matches[0]
    require(http.get('ordinal') == 0 and http.get('request_kind') == 'agent', 'first actual call must be the actor')
    contexts = [(row, line) for row, line in complete_prefix_rows(run_dir / 'context_requests.jsonl')
        if row.get('request_kind') == 'agent' and row.get('segment_index') == 0]
    require(len(contexts) == 1, 'first actor context missing or duplicated')
    context, context_line = contexts[0]
    proxy, proxy_link = joining.private_json(run_dir / 'actual_telemetry_proxy_binding_v2.json')
    listener, listener_link = joining.private_json(run_dir / 'actual_telemetry_proxy_listener_v2.json')
    require(listener.get('pid') == listener.get('socket_owner_pid') == proxy.get('pid')
        and listener.get('start_ticks') == proxy.get('start_ticks')
        and listener.get('upstream_endpoint') == proxy.get('upstream_endpoint'), 'proxy/listener owner differs')
    proxy = {**proxy, **listener, 'listener_sha256': listener_link['sha256']}
    terminals = [joining.private_json(path) for path in (artifact / 'capture').glob('terminal-*.json')]
    matches = [(row, link) for row, link in terminals if row.get('request_id') == call['response']['id']]
    require(len(matches) == 1, 'first native terminal missing or duplicated')
    terminal, terminal_link = matches[0]
    joined = joining.join_call(http, capture=artifact / 'capture', resident_dir=artifact / 'resident',
        selected=selected, terminal=terminal, terminal_link=terminal_link,
        expected_seed=collector.controller.SEEDS[0], expected_proxy=proxy)
    joined['segment_index'] = 0
    request, response = (json.loads(http[key]) for key in ('request_body_utf8', 'response_body_utf8'))
    joining.bind_runner_context(request, response, call, context, learning_actions=True)
    tokenizer_matches = [(row, line) for row, line in complete_prefix_rows(run_dir / 'actual_tokenizer_calls_v2.jsonl')
        if row.get('origin') == 'actual_ContextManager_tokenize_return' and row.get('pid') == http.get('pid')
        and type(row.get('time_ns')) is int and 0 < row['time_ns'] <= http.get('time_ns', -1)
        and joining.normalize_hosted_messages(row.get('messages', [])) == request.get('messages')
        and row.get('tools') is True and row.get('model') == request.get('model')]
    require(tokenizer_matches, 'first actual tokenizer receipt missing')
    tokenizer, tokenizer_line = tokenizer_matches[-1]
    require(tokenizer.get('input_token_ids') == joined['prompt_token_ids'] == context.get('input_token_ids')
        and tokenizer.get('input_tokens') == len(joined['prompt_token_ids']), 'first exact tokenizer/context prompt differs')
    case = cases.segment_case(call, joined, rollout_id=call['rollout_id'], seed=collector.controller.SEEDS[0],
        checkpoint=call['checkpoint_id'], task_id='fastapi_14301')
    links = [*cases.joined_links(joined), proxy_link, listener_link,
        {'path': str(parent_path), 'sha256': sha(parent_path)},
        {'path': str(snapshot_path), 'sha256': sha(snapshot_path)}]
    pins = {str(Path(link['path']).relative_to(ROOT)): link['sha256'] for link in links}
    for relative, digest in pins.items():
        require(sha(ROOT / relative) == digest, 'immutable first-call source changed')
    evidence = {'schema_version': 1, 'kind': 'real5_matched_cast_first_call_evidence_v1',
        'origin': 'actual_actor93_collector_complete_call', 'synthetic': False,
        'task_number': 5, 'instance_id': 'fastapi_14301', 'attempt_index': 0, 'seed': collector.controller.SEEDS[0],
        'actor_arithmetic_candidate': parent['actor_arithmetic_candidate'], 'original_service_owner': parent['original_service_owner'],
        'captured_actor_checkpoint_revision': call['checkpoint_id'], 'rollout_id': call['rollout_id'],
        'call': call, 'http': http, 'context': context, 'tokenizer': tokenizer, 'join': joined,
        'selected_admission_snapshot': {'path': str(snapshot_path), 'sha256': sha(snapshot_path)},
        'consumed_complete_jsonl_rows': [{'path': str(run_dir / name), 'line_utf8': line,
            'line_sha256': hashlib.sha256(line.encode()).hexdigest()} for name, line in
            [('training_calls.jsonl', call_line), ('actual_http_calls.jsonl', http_line),
             ('context_requests.jsonl', context_line), ('actual_tokenizer_calls_v2.jsonl', tokenizer_line)]],
        'source_sha256': pins, 'case': case,
        'complete_episode_reward_verified': False, 'genuine_K6_group_qualified': False,
        'numerical_actor_qualification': False, 'optimizer_admission': False}
    output.mkdir(mode=0o700)
    collector.save_new(output / 'first_call_evidence_v1.json', evidence)
    return {'path': str(output / 'first_call_evidence_v1.json'),
        'sha256': sha(output / 'first_call_evidence_v1.json'), 'action_count': len(case['generated']),
        'combined_tokens': len(case['prompt']) + len(case['generated']), 'optimizer_admission': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection-parent', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze(args.collection_parent, args.output)))
