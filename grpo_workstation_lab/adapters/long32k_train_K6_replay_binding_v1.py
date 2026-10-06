"""Freeze all six genuine TRAIN trajectories; replay every post-compaction action."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile

import long32k_train_K6_group_entry_v2 as collection
import summary_fidelity_API_projection_v2 as projection
import prepare_qat_rollouts as preparation

ROOT, LAB, require = collection.ROOT, collection.LAB, collection.require
DIRECTORY = LAB / 'experiments/LONG32KTRAINK6COLLECT1'
SEEDS = collection.capture.SEEDS
KIND = 'long32k_train_K6_actual_postcompaction_replay_evidence_v1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def optional_zero_summary_rows(path, absence_allowed, sources, absent_files):
    path = Path(path).resolve()
    require(path.is_relative_to(ROOT), 'Only original repository evidence admitted')
    relative = str(path.relative_to(ROOT))
    if not path.exists():
        require(absence_allowed, 'Positive summary/projection evidence file missing')
        absent_files[relative] = {'absent': True,
            'reason': 'Original terminal receipt, complete context/native joins and shared projection proof all verify zero summary activity'}
        return []
    sources[relative] = sha(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_group(manifest, completed, contract, legacy):
    require(manifest['id'] == 'LONG32KTRAINK6COLLECT1' and manifest['optimizer_admission'] is False
        and manifest['canonical_matched_policy_qualified'] is False
        and completed['kind'] == 'genuine_neutral_TRAIN_K6_collection_v1'
        and completed['status'] == 'six_terminal_attempts_complete_capture'
        and completed['task_number'] == 19 and completed['instance_id'] == 'rich_4070'
        and completed['partition'] == 'train' and completed['legacy_partition'] == 'development_excluded'
        and completed['planned_attempts'] == completed['terminal_attempts'] == 6
        and len(completed['episodes']) == len(manifest['episodes']) == 6
        and completed['actual_compactions'] > 0 and completed['retry_count'] == 0
        and completed['optimizer_admission'] is False and completed['canonical_matched_policy_qualified'] is False,
        'Complete original six-attempt TRAIN collection with genuine compaction required')
    roles = {task['instance_id']: role for role, groups in contract['partitions'].items()
        for cluster in groups for task in cluster['tasks']}
    require(roles.get('rich_4070') == 'train' and 'rich_4070' in legacy['excluded_development_ids'],
        'Current TRAIN role and legacy development-exposure caveat must both remain explicit')
    for index, (row, receipt) in enumerate(zip(manifest['episodes'], completed['episodes'])):
        require((row['task_number'], row['instance_id'], row['arm'], row['seed']) ==
            (19, 'rich_4070', 'base', SEEDS[index])
            and (receipt['attempt_index'], receipt['seed'], receipt['status']) == (index, SEEDS[index], 'complete')
            and type(receipt['resolved']) is bool and receipt['Docker_cleanup_verified'] is True
            and receipt['independent_original_task_reset_verified'] is True
            and receipt['effective_runner_timeout_seconds'] == 1800
            and receipt['not_started_due_group_budget'] is False,
            'All original reset attempts, rewards and full attempt bounds are required')
    require(completed['actual_compactions'] == sum(x['actual_compactions'] for x in completed['episodes'])
        and completed['failure_attempts_including_unresolved'] == sum(not x['resolved'] for x in completed['episodes']),
        'Original complete-group counts or unresolved outcomes changed')


def freeze(output):
    sources, absent_files = {}, {}

    def read(path):
        path = Path(path).resolve()
        require(path.is_relative_to(ROOT), 'Only original repository evidence admitted')
        sources[str(path.relative_to(ROOT))] = sha(path)
        return json.loads(path.read_text())

    def rows(path):
        path = Path(path).resolve()
        require(path.is_relative_to(ROOT), 'Only original repository evidence admitted')
        sources[str(path.relative_to(ROOT))] = sha(path)
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    manifest = read(DIRECTORY / 'manifest.json'); completed = read(DIRECTORY / 'result.json')
    contract = read(LAB / 'configs/evaluation_contract_v2.json')
    legacy = read(ROOT / 'benchmarks/resum_task_splits.json')
    require(read(ROOT / 'benchmarks/task_ids.json')[18] == 'rich_4070', 'Canonical task number changed')
    check_group(manifest, completed, contract, legacy)

    class ReadOnlyProbe:
        controls = collection.actor.controls
        join = staticmethod(collection.native_join)

    actor_capture = collection.actor.ARTIFACT / 'capture'
    terminal_catalog = {}
    for path in actor_capture.glob('terminal-*.json'):
        request_id = json.loads(path.read_text()).get('request_id')
        terminal_catalog.setdefault(request_id, []).append(path)
    episodes, all_cases, selected, request_ids, native_ids, rollout_ids = [], [], [], set(), set(), set()
    checkpoint, task_identity = None, None
    for index, (row, receipt) in enumerate(zip(manifest['episodes'], completed['episodes'])):
        run = DIRECTORY / 'group' / ('attempt_%02d_seed_%d' % (index, SEEDS[index]))
        require(Path(row['argv'][row['argv'].index('--output-dir')+1]).resolve() == run
            and Path(receipt['output_directory']).resolve() == run, 'Original attempt namespace changed')
        saved = read(run / 'collection_attempt_result_v1.json')
        require(saved == receipt, 'Terminal group/attempt receipt changed')
        raw_result = read(run / 'result.json'); raw = read(run / 'trajectory.json')
        require(sources[str((run / 'result.json').relative_to(ROOT))] == receipt['result_sha256'],
            'Original graded result bytes changed')
        visible, proof = projection.validate_projection_receipts(run, raw)
        require(proof == receipt['raw_to_acting_API_projection_proof']
            and proof['complete_per_message_source_equality_verified'] is True
            and proof['first_two_projected_base_messages_verified'] is True
            and proof['raw_trajectory_preserved'] is True
            and proof['raw_message_count'] == proof['projected_message_count'] == len(raw['messages']),
            'Exact full raw-to-acting-API projection required for every original attempt')
        rebound = collection.previous._validate(row, run, manifest, ReadOnlyProbe)
        require(all(receipt.get(key) == value for key, value in rebound.items()), 'Original all-call native join changed')
        require(raw_result['verification']['resolved'] == receipt['resolved'] and raw_result['policy_version'] == 'base',
            'Original reward or base policy changed')
        current = tuple(raw_result[key] for key in ('snapshot_head', 'base_commit', 'grader_version', 'grader_image_id'))
        if task_identity is None: task_identity = current
        require(current == task_identity, 'Independent task state/grader changed across attempts')
        if checkpoint is None: checkpoint = raw_result['policy_checkpoint']
        require(raw_result['policy_checkpoint'] == checkpoint and raw_result['rollout_id'] not in rollout_ids,
            'Checkpoint or original rollout identity changed')
        rollout_ids.add(raw_result['rollout_id'])
        joins = receipt['actual_HTTP_raw_and_all3PP_joins']; responses = {}
        captured_http = rows(run / 'actual_http_calls.jsonl')
        require(len(captured_http) == len(joins), 'Full original HTTP/native join count changed')
        for captured, link in zip(captured_http, joins):
            body, response = json.loads(captured['request_body_utf8']), json.loads(captured['response_body_utf8'])
            request_id = response['id']; native = link['native_all_PP']['native']
            require(request_id == link['request_id'] and request_id not in request_ids
                and native['native_request_id'] not in native_ids, 'Request identity reused across six original attempts')
            request_ids.add(request_id); native_ids.add(native['native_request_id']); responses[request_id] = (body, response, link)
            for pp in link['native_all_PP']['all_pp']:
                require(sha(pp['before_path']) == pp['before_sha256'] and sha(pp['after_path']) == pp['after_sha256'],
                    'Original all-PP resident source changed')
                read(pp['before_path']); read(pp['after_path'])
            terminal_matches = terminal_catalog.get(request_id, [])
            require(len(terminal_matches) == 1 and sha(terminal_matches[0]) == link['native_all_PP']['native_terminal_sha256'],
                'Exactly one unchanged original native terminal required')
            read(terminal_matches[0])
            worker = next(w for w in manifest['workers'] if w['pp_rank'] == 2)
            native_digest = hashlib.sha256(native['native_request_id'].encode()).hexdigest()
            paths = list(actor_capture.glob(f'worker-{worker["pid"]}-{native_digest[:24]}-*.json'))
            require(bool(paths), 'Original native worker token receipts missing')
            for path in paths: read(path)
        require(len(responses) == receipt['actual_HTTP_requests'], 'Complete agent/compactor call coverage required')
        calls = rows(run / 'training_calls.jsonl'); requests = rows(run / 'context_requests.jsonl')
        no_summary = (receipt['actual_compactions'] == receipt['raw_frozen_compactor_calls'] == 0
            and proof['projection_records'] == 0
            and not any(x.get('request_kind', '').startswith('summary') or x.get('kind', '').startswith('summary')
                for x in requests)
            and all(x['request_kind'] == 'agent' for x in joins))
        events = optional_zero_summary_rows(run / 'context_events.jsonl', no_summary, sources, absent_files)
        rows(run / 'actual_tokenizer_calls_v2.jsonl')
        compactor_rows = optional_zero_summary_rows(run / 'frozen_compactor_raw_calls.jsonl', no_summary, sources, absent_files)
        require(len(compactor_rows) == receipt['raw_frozen_compactor_calls'], 'Original nonlearning compactor count changed')
        for name in ('server_config.json', 'parent_owned_Docker_cleanup_v1.json',
                     'collection_effective_attempt_bound_v2.json', 'collection_actual_runner_wall_v2.json'):
            read(run / name)
        projection_path = run / projection.RECEIPTS
        projection_rows = optional_zero_summary_rows(projection_path, no_summary, sources, absent_files)
        require(len(projection_rows) == proof['projection_records'], 'Shared projection receipt count changed')
        require(sources[str((run / 'trajectory.json').relative_to(ROOT))] == proof['raw_trajectory_file_sha256']
            and sources.get(str(projection_path.relative_to(ROOT))) == proof['projection_receipts_sha256'],
            'Original raw trajectory/projection receipt bytes changed')
        require(len(calls) == receipt['agent_learning_calls'] == raw_result['model_calls']
            and 0 < len(calls) <= 128 and [x['segment_index'] for x in calls] == list(range(len(calls))),
            'Every original ordinary and post-compaction agent call exactly once required')
        detail = {}
        segments = preparation.segments_from_capture(requests, calls, events, checkpoint,
            task_id='rich_4070', rollout_id=raw_result['rollout_id'], summary_checkpoint=checkpoint,
            input_cap=32768, output_cap=2048, context=32768, detail_out=detail, trajectory_messages=visible)
        require(len(segments) == len(calls), 'Original complete-call preparation changed')
        start = len(all_cases)
        for call, segment in zip(calls, segments):
            body, response, link = responses[call['response']['id']]
            require(link['request_kind'] == 'agent', 'Compactor must remain nonlearning')
            native = link['native_all_PP']['native']; prompt = call['prompt_token_ids']
            generated, scores = call['completion_token_ids'], call['selected_logprobs']
            require(call['training_eligible'] is True and call['policy_version'] == 'base'
                and call['served_model'] == collection.actor.controls.MODEL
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
                'Raw original actions/probabilities/masks changed')
            case = {'segment_index': len(all_cases), 'episode_segment_index': call['segment_index'],
                'rollout_index': index, 'rollout_id': raw_result['rollout_id'], 'seed': SEEDS[index],
                'resum_segment_index': segment['resum_segment_index'], 'prompt': prompt, 'generated': generated,
                'server_scores': scores, 'action_positions': list(range(len(prompt), len(prompt)+len(generated))),
                'native_request_id': native['native_request_id'], 'external_request_id': native['external_request_id'],
                'native_finish_reason': native['finish_reason'], 'http_finish_reason': native['http_finish_reason'],
                'stop_reason': native['stop_reason']}
            all_cases.append(case)
            if segment['resum_segment_index'] > 0: selected.append(case['segment_index'])
        episodes.append({'rollout_index': index, 'seed': SEEDS[index], 'rollout_id': raw_result['rollout_id'],
            'run_directory': str(run), 'resolved': receipt['resolved'], 'reward': int(receipt['resolved']),
            'actual_compactions': receipt['actual_compactions'], 'all_agent_calls': len(calls),
            'all_agent_actions': sum(len(x['generated']) for x in all_cases[start:]),
            'postcompaction_calls': sum(x['resum_segment_index'] > 0 for x in all_cases[start:]),
            'raw_to_acting_API_projection_proof': proof, 'compaction_details': detail,
            'original_terminal_receipt': receipt})
    require(selected, 'At least one actual post-compaction call is required; zero-summary group stays unqualified')
    for relative, expected in manifest['source_sha256'].items():
        require(sha(ROOT / relative) == expected, 'Original collection source changed')
        require(relative not in sources or sources[relative] == expected, 'Original source pin conflict')
        sources[relative] = expected
    for source in (__file__, collection.__file__, projection.__file__, projection.previous.__file__, preparation.__file__):
        sources[str(Path(source).relative_to(ROOT))] = sha(source)
    selected_cases = [all_cases[index] for index in selected]
    value = {'kind': KIND, 'synthetic': False, 'task_number': 19, 'instance_id': 'rich_4070',
        'partition': 'train', 'legacy_partition': 'development_excluded', 'planned_rollouts': 6,
        'validation_only': False, 'diagnostic_only': True, 'optimizer_admission': False,
        'canonical_matched_policy_qualified': False, 'whole_K6_training_admission': False,
        'policy_version': 'base', 'checkpoint_id': checkpoint, 'actual_compactions': completed['actual_compactions'],
        'rewards': [row['reward'] for row in episodes], 'episodes': episodes,
        'total_raw_agent_calls': len(all_cases), 'total_raw_agent_actions': sum(len(x['generated']) for x in all_cases),
        'postcompaction_calls': len(selected), 'postcompaction_actions': sum(len(x['generated']) for x in selected_cases),
        'postcompaction_combined_tokens_sum': sum(len(x['prompt'])+len(x['generated']) for x in selected_cases),
        'postcompaction_combined_tokens_squared_sum': sum((len(x['prompt'])+len(x['generated']))**2 for x in selected_cases),
        'postcompaction_head_chunks128': sum((len(x['generated'])+127)//128 for x in selected_cases),
        'postcompaction_max_combined_tokens': max(len(x['prompt'])+len(x['generated']) for x in selected_cases),
        'all_agent_cases': all_cases, 'postcompaction_case_indices': selected, 'source_sha256': sources,
        'verified_zero_summary_absent_files': absent_files,
        'scope': 'All six original outcomes and every ordinary/post-compaction agent action are retained; numerical replay evaluates every action of every actual post-compaction call. A subset pass cannot admit whole-K6 training. Frozen compactor is nonlearning; its raw/native/source evidence is preserved.'}
    for relative, expected in sources.items(): require(sha(ROOT / relative) == expected, 'Evidence changed during freeze')
    for relative in absent_files: require(not (ROOT / relative).exists(), 'Verified absent summary file appeared during freeze')
    with Path(output).open('x') as stream: json.dump(value, stream, sort_keys=True, allow_nan=False); stream.write('\n')
    return value


def validate(spec, pins):
    path = Path(spec['path']).resolve()
    require(path.is_relative_to(ROOT) and sha(path) == spec['sha256']
        and pins.get(str(path.relative_to(ROOT))) == spec['sha256'], 'Frozen actual evidence differs')
    value = json.loads(path.read_text())
    require(value['kind'] == KIND and value['synthetic'] is False and value['partition'] == 'train'
        and value['planned_rollouts'] == 6 and value['validation_only'] is False
        and value['diagnostic_only'] is True and value['optimizer_admission'] is False
        and value['whole_K6_training_admission'] is False, 'Standalone real TRAIN subset diagnostic required')
    for relative, expected in value['source_sha256'].items():
        require(pins.get(relative) == expected and sha(ROOT / relative) == expected, 'Frozen raw/source coverage missing')
    for relative in value['verified_zero_summary_absent_files']:
        require(not (ROOT / relative).exists(), 'Verified absent original summary file appeared')
    with tempfile.TemporaryDirectory() as directory: rebound = freeze(Path(directory) / 'rebound.json')
    require(rebound == value, 'Original full six-episode context/summary/native/action rejoin changed')
    return value, [value['all_agent_cases'][index] for index in value['postcompaction_case_indices']]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--output', type=Path, required=True)
    freeze(parser.parse_args().output)
