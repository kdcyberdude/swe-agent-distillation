"""Exactly six fresh ordered inference cells; no automatic full-panel expansion."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
from controlled_resum_4090_common_v1 import ACTOR, ACTOR_UNIT, PANEL, PANEL_UNIT, ROOT, LAB, digest, load, owner_gate, p, require
from group_rollout_real5_v1 import run_bounded
from real5_cleanup_v1 import AttemptDockerCleanup
from real5_live_witness_v1 import ServiceWitness, DockerWitness


def rows(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def validate_episode(cell, directory, config_sha):
    result = load(directory / 'result.json')
    context = 262144 if cell['arm'] == 'append262k' else 32768
    expected = {'status': 'complete', 'instance_id': cell['instance_id'],
        'model': 'gemma-4-31b-it-qat-w4a16-ct', 'policy_version': 'base',
        'context_window': context, 'max_output_tokens_per_call': 8192,
        'history_mode': {'append262k': 'append', 'recent32k': 'recent', 'summary32k': 'summary'}[cell['arm']],
        'max_steps': 60, 'tool_timeout_seconds': 300, 'capture_training_data': True,
        'sampling': {'temperature': .6, 'top_p': .95, 'seed': 42},
        'server_config_sha256': config_sha}
    require(all(result.get(k) == v for k, v in expected.items()), 'Actual cell config differs')
    require(type(result.get('verification', {}).get('resolved')) is bool
        and bool(result.get('grader_image_id')) and bool(result.get('grader_version')), 'External grader identity/result missing')
    require(digest(directory / 'server_config.json') == config_sha, 'Saved actor config differs')
    learning = iter(rows(directory / 'training_calls.jsonl'))
    requests, agent_count, summary_count, action_count = [], 0, 0, 0
    request_ids = set()
    for call in rows(directory / 'actual_http_calls.jsonl'):
        require(call.get('origin') == 'actual_loopback_HTTP' and call.get('http_status') == 200
            and call.get('proxy_upstream_endpoint') == 'http://127.0.0.1:8011/v1', 'Actual HTTP capture failed or endpoint changed')
        request, response = call['request_body_utf8'].encode(), call['response_body_utf8'].encode()
        require(hashlib.sha256(request).hexdigest() == call['request_body_sha256']
            and hashlib.sha256(response).hexdigest() == call['response_body_sha256'], 'Actual HTTP bytes changed')
        body, output = json.loads(request), json.loads(response)
        require(isinstance(output.get('id'), str) and output['id'] not in request_ids, 'Actual HTTP request ID repeated')
        request_ids.add(output['id'])
        kind = call['request_kind']; cap = 2048 if kind == 'frozen_compactor' else 8192
        require(kind in ('agent', 'frozen_compactor') and body['model'] == result['model']
            and body['temperature'] == .6 and body['top_p'] == .95 and body['seed'] == 42
            and body['stream'] is False and body['logprobs'] is True
            and body['top_k'] == (64 if kind == 'frozen_compactor' else 0)
            and 0 < body['max_tokens'] <= cap, 'Actual sampling/request role differs')
        prompt, choice = output['prompt_token_ids'], output['choices'][0]
        generated = choice['token_ids']; scores = [x['logprob'] for x in choice['logprobs']['content']]
        require(len(scores) == len(generated) > 0 and all(math.isfinite(x) for x in scores)
            and len(generated) <= body['max_tokens'] and len(prompt) + body['max_tokens'] <= (context if kind == 'agent' else 32768) - 256,
            'Actual token/density/reservation capture differs')
        if kind == 'agent':
            captured = next(learning)
            require(captured['prompt_token_ids'] == prompt and captured['completion_token_ids'] == generated
                and captured['selected_logprobs'] == scores, 'Learning capture differs from actual sampled HTTP tokens/scores')
            agent_count += 1; action_count += len(generated)
        else:
            summary_count += 1
        requests.append({'request_kind': kind, 'request_id': output['id'],
            'request_sha256': call['request_body_sha256'], 'response_sha256': call['response_body_sha256'],
            'prompt_tokens': len(prompt), 'generated_tokens': len(generated)})
    require(next(learning, None) is None and agent_count == result['model_calls'] > 0,
        'Completed actual agent call count differs')
    stats = load(directory / 'context_stats.json')
    require(summary_count >= stats['summary_count'], 'Summary count missing from HTTP capture')
    return {'status': 'complete', 'resolved': result['verification']['resolved'],
        'model_calls': agent_count, 'action_tokens': action_count, 'summary_requests': summary_count,
        'accepted_compactions': stats['summary_count'], 'elapsed_seconds': result['elapsed_seconds'],
        'usage': {k: v for k, v in result['usage'].items() if k != 'per_call_usage'},
        'context_stats': stats, 'actual_HTTP_requests': requests,
        'result_sha256': digest(directory / 'result.json'),
        'grader_version': result['grader_version'], 'grader_image_id': result['grader_image_id'],
        'snapshot_head': result['snapshot_head'], 'base_commit': result['base_commit'],
        'model_revision': result['model_revision'], 'harness_version': result['harness_version'],
        'native_all_PP_density_join_verified': False,
        'raw_model_scores_are_behavior_sampling_density': False,
        'optimizer_admission': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    require(args.manifest.resolve() == PANEL / 'manifest.json', 'Exact fresh panel manifest required')
    manifest = owner_gate(args.manifest, PANEL_UNIT)
    cells = manifest['initial_cells']
    require(len(cells) == 6 and [x['canonical_task_number'] for x in cells] == [3, 3, 3, 4, 4, 4], 'Only initial two complete triplets authorized')
    config = ACTOR / 'server_config.json'; config_sha = digest(config)
    actor = load(ACTOR / 'parent_owned_v1.json')
    require(actor == manifest['original_actor_owner'] and config_sha == manifest['server_config_sha256'], 'Original actor/config binding differs')
    service = ServiceWitness(unit=ACTOR_UNIT, config_path=config, base_url='http://127.0.0.1:8011/v1',
        expected_gpu_uuids=manifest['expected_actor_gpu_uuids'])
    initial = service()
    require(initial['main_pid'] == actor['main_pid'] and initial['invocation_id'] == actor['invocation_id']
        and initial['main_start_ticks'] == actor['main_start_ticks'], 'Original actor invocation differs')
    p.create(PANEL / 'initial_actual_service_snapshot_v1.json', initial)
    start = time.monotonic(); results = []
    grader = None
    task_identity = {}; request_ids = set()
    for index, cell in enumerate(cells):
        require(time.monotonic() - start < 11200, 'Whole first-stage bound reached')
        before = service()
        directory = Path(cell['output_directory'])
        require(not directory.exists() and PANEL in directory.parents, 'Create-only cell path collision')
        directory.mkdir(parents=True, mode=0o700)
        require(DockerWitness()(directory), 'Owned Docker orphan before cell')
        environment = {k: v for k, v in os.environ.items() if not k.startswith('GRPO_LAB_')}
        environment.update(GRPO_LAB_BOUNDED_DOCKER='1', GRPO_LAB_K6_EXPECTED_BASE_URL='http://127.0.0.1:8011/v1',
            OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
        row = {'order': index, 'task_number': cell['canonical_task_number'], 'instance_id': cell['instance_id'],
            'arm': cell['arm'], 'seed': 42, 'service_before': before, 'resolved': False}
        try:
            code = run_bounded(cell['argv'], directory, 1800, environment)
            require(code == 0, 'Episode exit code differs: ' + str(code))
            row.update(validate_episode(cell, directory, config_sha))
            identity = (row['grader_version'], row['grader_image_id'])
            if grader is None:
                grader = identity
            require(grader == identity, 'Grader changed across controlled cells')
            task_key = (row['snapshot_head'], row['base_commit'], row['model_revision'], row['harness_version'])
            require(cell['instance_id'] not in task_identity or task_identity[cell['instance_id']] == task_key,
                'Task snapshot/model/harness changed across arms')
            task_identity[cell['instance_id']] = task_key
            fresh_ids = {x['request_id'] for x in row['actual_HTTP_requests']}
            require(not (fresh_ids & request_ids), 'HTTP request ID reused across cells')
            request_ids.update(fresh_ids)
        except Exception as error:
            row.update(status='timeout' if isinstance(error, TimeoutError) else 'error',
                error_type=type(error).__name__, error=str(error), resolved=False,
                failure_counted=True, raw_artifacts_preserved=True)
        finally:
            cleanup = AttemptDockerCleanup(max_seconds=60)(directory)
            p.create(directory / 'owned_Docker_cleanup_v1.json', cleanup)
        row['service_after'] = service()
        row['Docker_cleanup_verified'] = cleanup['reconciled']
        p.create(directory / 'controlled_cell_result_v1.json', row)
        results.append(row)
        print(json.dumps({'event': 'controlled_cell_terminal', 'order': index,
            'task_number': row['task_number'], 'arm': row['arm'], 'status': row['status'],
            'resolved': row['resolved'], 'accepted_compactions': row.get('accepted_compactions')}), flush=True)
    triplets = [results[i:i + 3] for i in (0, 3)]
    p.create(PANEL / 'result.json', {'status': 'initial_two_controlled_triplets_terminal',
        'episodes': results, 'terminal_triplets': 2,
        'all3_externally_verified_complete_triplets': sum(all(x['status'] == 'complete' for x in t) for t in triplets),
        'wall_seconds': time.monotonic() - start, 'automatic_expansion': False,
        'optimizer_admission': False, 'canonical_matched_policy_qualified': False,
        'learning_gain_or_population_generalization_established': False})


if __name__ == '__main__':
    main()
