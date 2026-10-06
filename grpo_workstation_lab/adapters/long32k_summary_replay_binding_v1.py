"""Freeze genuine validation postcompaction calls without changing raw density."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import long32k_summary_episode_entry_v1 as episode
import prepare_qat_rollouts as preparation

ROOT, LAB = episode.R, episode.G
DIRECTORY = LAB / 'experiments/LONG32KSUMMARYEPISODE1'
RUN = DIRECTORY / 'base/attempt_00_seed_2026100302'
require = episode.require


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(output):
    sources = {}
    def read(path):
        path = Path(path).resolve()
        require(path.is_relative_to(ROOT), 'Only repository evidence admitted')
        sources[str(path.relative_to(ROOT))] = sha(path)
        return json.loads(path.read_text())
    def rows(path):
        path = Path(path).resolve()
        sources[str(path.relative_to(ROOT))] = sha(path)
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    manifest = read(DIRECTORY / 'manifest.json')
    completed = read(DIRECTORY / 'result.json')
    raw_result = read(RUN / 'result.json')
    require(manifest['id'] == 'LONG32KSUMMARYEPISODE1' and manifest['optimizer_admission'] is False
        and manifest['canonical_matched_policy_qualified'] is False
        and completed['status'] == 'base_validation_episode_actual_capture_complete'
        and completed['task_number'] == 61 and completed['instance_id'] == 'fastapi_14349'
        and completed['seed'] == 2026100302 and completed['Docker_cleanup_verified'] is True
        and completed['actual_compactions'] > 0, 'Complete genuine validation compaction required')
    require(read(ROOT / 'benchmarks/task_ids.json')[60] == 'fastapi_14349', 'Canonical task number differs')
    contract = read(LAB / 'configs/evaluation_contract_v2.json')
    partitions = contract['partitions']
    validation = {task['instance_id'] for cluster in partitions['validation'] for task in cluster['tasks']}
    training = {task['instance_id'] for cluster in partitions['train'] for task in cluster['tasks']}
    require('fastapi_14349' in validation and 'fastapi_14349' not in training, 'Validation task cannot enter training')
    actual_joins, responses = [], {}
    for captured in rows(RUN / 'actual_http_calls.jsonl'):
        require(captured['origin'] == 'actual_loopback_HTTP' and captured['http_status'] == 200
            and captured['proxy_upstream_endpoint'] == manifest['base_url'] == 'http://127.0.0.1:8028/v1',
            'Actual clean original actor HTTP required')
        body_raw, response_raw = captured['request_body_utf8'].encode(), captured['response_body_utf8'].encode()
        require(hashlib.sha256(body_raw).hexdigest() == captured['request_body_sha256']
            and hashlib.sha256(response_raw).hexdigest() == captured['response_body_sha256'], 'Raw HTTP bytes changed')
        body, response = json.loads(body_raw), json.loads(response_raw)
        require(body['model'] == episode.actor.controls.MODEL and body['seed'] == 2026100302
            and body['include_reasoning'] is True, 'Base-only neutral source differs')
        require(response['id'] not in responses, 'HTTP response reused')
        responses[response['id']] = (body, response)
        # Direct read-only original join; no service gate/wait/HTTP controller.
        joined = episode.native_join(manifest, body, response)
        actual_joins.append({'request_kind': captured['request_kind'], 'request_id': response['id'],
            'raw_request_sha256': captured['request_body_sha256'], 'raw_response_sha256': captured['response_body_sha256'],
            'native_all_PP': joined})
        for link in joined['all_pp']:
            require(sha(link['before_path']) == link['before_sha256']
                and sha(link['after_path']) == link['after_sha256'], 'PP source changed')
            read(link['before_path']); read(link['after_path'])
        for path in episode.actor.ARTIFACT.joinpath('capture').glob('terminal-*.json'):
            value = json.loads(path.read_text())
            if value.get('request_id') == response['id']:
                require(sha(path) == joined['native_terminal_sha256'], 'Native terminal changed')
                read(path)
        worker = next(row for row in manifest['workers'] if row['pp_rank'] == 2)
        native_digest = hashlib.sha256(joined['native']['native_request_id'].encode()).hexdigest()
        for path in episode.actor.ARTIFACT.joinpath('capture').glob(f'worker-{worker["pid"]}-{native_digest[:24]}-*.json'):
            read(path)
    require(actual_joins == completed['actual_HTTP_raw_and_all3PP_joins'], 'Root completed all-call joins changed')
    calls = rows(RUN / 'training_calls.jsonl')
    requests, events = rows(RUN / 'context_requests.jsonl'), rows(RUN / 'context_events.jsonl')
    trajectory = read(RUN / 'trajectory.json')
    rows(RUN / 'actual_tokenizer_calls_v2.jsonl')
    rows(RUN / 'frozen_compactor_raw_calls.jsonl')
    read(RUN / 'server_config.json'); read(RUN / 'parent_owned_Docker_cleanup_v1.json')
    require(len(calls) == completed['agent_learning_calls'] == raw_result['model_calls']
        and 0 < len(calls) <= 64 and [call['segment_index'] for call in calls] == list(range(len(calls))),
        'All original learning calls exactly once required')
    detail = {}
    segments = preparation.segments_from_capture(requests, calls, events, raw_result['policy_checkpoint'],
        task_id='fastapi_14349', rollout_id=raw_result['rollout_id'],
        summary_checkpoint=raw_result['policy_checkpoint'], input_cap=32768, output_cap=2048,
        context=32768, detail_out=detail, trajectory_messages=trajectory['messages'])
    by_id = {row['request_id']: row for row in actual_joins if row['request_kind'] == 'agent'}
    require(len(by_id) == len(calls), 'Duplicate or missing agent request IDs')
    replay = []
    for call, segment in zip(calls, segments):
        link = by_id[call['response']['id']]; native = link['native_all_PP']['native']
        body, response = responses[call['response']['id']]
        prompt, generated, scores = call['prompt_token_ids'], call['completion_token_ids'], call['selected_logprobs']
        require(call['training_eligible'] is True and call['policy_version'] == 'base'
            and call['served_model'] == episode.actor.controls.MODEL
            and prompt == response['prompt_token_ids']
            and type(body['max_tokens']) is int and 0 < body['max_tokens'] <= 2048
            and len(prompt) + body['max_tokens'] <= 32768
            and native['status'] == 'complete_neutral_density' and native['generated_token_ids'] == generated
            and native['raw_model_logprobs'] == native['sampling_logprobs'] == scores
            and len(prompt) + len(generated) <= 32768 and 0 < len(generated) <= 2048
            and all(type(x) is int and x >= 0 for x in prompt + generated)
            and all(type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in scores)
            and segment['input_ids'] == prompt + generated
            and segment['action_mask'] == [False] * len(prompt) + [True] * len(generated)
            and segment['old_logprobs'] == [None] * len(prompt) + scores,
            'Raw complete actor actions/probabilities/policy changed')
        if segment['resum_segment_index'] > 0:
            replay.append({'segment_index': call['segment_index'], 'resum_segment_index': segment['resum_segment_index'],
                'prompt': prompt, 'generated': generated, 'server_scores': scores,
                'action_positions': list(range(len(prompt), len(prompt) + len(generated))),
                'native_request_id': native['native_request_id'], 'external_request_id': native['external_request_id'],
                'native_finish_reason': native['finish_reason'], 'http_finish_reason': native['http_finish_reason'],
                'stop_reason': native['stop_reason']})
    require(replay and len(replay) == sum(segment['resum_segment_index'] > 0 for segment in segments),
        'Every genuine postcompaction call required')
    for relative, expected in manifest['source_sha256'].items():
        require(sha(ROOT / relative) == expected, 'Original episode source changed')
        sources[relative] = expected
    for source in (__file__, episode.__file__, preparation.__file__):
        sources[str(Path(source).relative_to(ROOT))] = sha(source)
    value = {'kind': 'long32k_summary_actual_postcompaction_replay_evidence_v1', 'synthetic': False,
        'validation_only': True, 'optimizer_admission': False, 'canonical_matched_policy_qualified': False,
        'task_number': 61, 'instance_id': 'fastapi_14349', 'seed': 2026100302,
        'run_directory': str(RUN), 'rollout_id': raw_result['rollout_id'], 'policy_version': 'base',
        'checkpoint_id': raw_result['policy_checkpoint'], 'actual_compactions': completed['actual_compactions'],
        'full_agent_calls': len(calls), 'postcompaction_calls': len(replay),
        'postcompaction_actions': sum(len(case['generated']) for case in replay),
        'compaction_details': detail, 'cases': replay, 'source_sha256': sources,
        'scope': 'Every captured action in every call after a genuine accepted summary. Frozen compactor is nonlearning; raw original behavior untouched; validation never optimizer data.'}
    for relative, expected in sources.items(): require(sha(ROOT / relative) == expected, 'Evidence changed during freeze')
    with Path(output).open('x') as stream: json.dump(value, stream, sort_keys=True, allow_nan=False); stream.write('\n')
    return value


def validate(spec, pins):
    path = Path(spec['path']).resolve()
    require(path.is_relative_to(ROOT) and sha(path) == spec['sha256']
        and pins.get(str(path.relative_to(ROOT))) == spec['sha256'], 'Frozen actual evidence differs')
    value = json.loads(path.read_text())
    require(value['kind'] == 'long32k_summary_actual_postcompaction_replay_evidence_v1'
        and value['synthetic'] is False and value['validation_only'] is True
        and value['optimizer_admission'] is False, 'Standalone actual validation scope required')
    for relative, expected in value['source_sha256'].items():
        require(pins.get(relative) == expected and sha(ROOT / relative) == expected, 'Frozen raw/source coverage missing')
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        rebound = freeze(Path(directory) / 'rebound.json')
    require(rebound == value, 'Actual original context/summary/native/action rejoin changed')
    return value, value['cases']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--output', type=Path, required=True)
    freeze(parser.parse_args().output)
