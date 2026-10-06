"""Diagnostic exact-prefix chains; no learner change or optimizer qualification."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan(calls):
    chains = []
    original_positions = actions = exact_edges = 0
    for index, call in enumerate(calls):
        prompt, generated, scores = call['prompt_token_ids'], call['completion_token_ids'], call['selected_logprobs']
        if (not prompt or not generated or len(generated) != len(scores) or len(prompt) + len(generated) > 32768
            or any(type(token) is not int or token < 0 for token in prompt + generated)
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in scores)
            or call.get('training_eligible') is not True):
            raise ValueError('Every original real action/token/behavior value must remain exact')
        full = prompt + generated
        original_positions += len(full); actions += len(generated)
        extend = False
        if index:
            prior = calls[index - 1]
            previous_full = prior['prompt_token_ids'] + prior['completion_token_ids']
            same = all(call[key] == prior[key] for key in ('task_id', 'rollout_id', 'checkpoint_id', 'policy_version', 'resum_segment_index'))
            extend = same and len(prompt) >= len(previous_full) and prompt[:len(previous_full)] == previous_full
        if not extend:
            chains.append({'original_call_indices': [], 'resum_segment_index': call['resum_segment_index'], 'actions': []})
        else:
            exact_edges += 1
        chain = chains[-1]
        chain['original_call_indices'].append(index)
        chain['input_ids'] = full
        chain['actions'].append({'original_call_index': index, 'positions': list(range(len(prompt), len(full))),
            'token_ids': list(generated), 'immutable_behavior_logprobs': list(scores)})
    for chain in chains:
        positions = [position for item in chain['actions'] for position in item['positions']]
        if len(positions) != len(set(positions)):
            raise ValueError('Original action positions overlap inside exact chain')
        for item in chain['actions']:
            if [chain['input_ids'][position] for position in item['positions']] != item['token_ids']:
                raise ValueError('Exact prefix chain substituted an original action token')
    chained_positions = sum(len(chain['input_ids']) for chain in chains)
    return {'original_calls': len(calls), 'original_actions': actions, 'exact_prefix_edges': exact_edges,
        'maximal_chains': len(chains), 'longest_chain_calls': max((len(chain['original_call_indices']) for chain in chains), default=0),
        'original_causal_positions': original_positions, 'chained_causal_positions': chained_positions,
        'causal_positions_saved': original_positions - chained_positions,
        'causal_position_reduction_fraction': 1 - chained_positions / original_positions if original_positions else 0,
        'chains': chains, 'optimizer_admission': False, 'timing_speedup_claim': False,
        'interval_denominators_changed': False, 'native_current_values_replaced': False}


def saved_manifest(manifest_path, prepared_path):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    if len(manifest['episodes']) != 6:
        raise ValueError('All six original prespecified attempts required')
    prepared_path = Path(prepared_path).resolve()
    prepared = json.loads(prepared_path.read_text())
    if len(prepared) != 6 or len({record['rollout_id'] for record in prepared}) != 6:
        raise ValueError('Canonical prepared compaction intervals for all six attempts required')
    prepared_by_id = {record['rollout_id']: record for record in prepared}
    episodes = []
    for row in manifest['episodes']:
        run = Path(row['output_directory']); result = run / 'result.json'
        item = {'index': row['attempt_index'], 'seed': row['seed'], 'source_directory': str(run), 'status': 'pending'}
        if result.is_file():
            raw = json.loads(result.read_text())
            item['status'] = raw['status']
            if raw['status'] == 'complete':
                source = run / 'training_calls.jsonl'
                calls = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
                record = prepared_by_id[raw['rollout_id']]
                if len(record['segments']) != len(calls):
                    raise ValueError('Prepared call coverage differs from original raw capture')
                for call, segment in zip(calls, record['segments']):
                    prompt, output = call['prompt_token_ids'], call['completion_token_ids']
                    if (segment['input_ids'] != prompt + output
                        or segment['action_mask'] != [False] * len(prompt) + [True] * len(output)
                        or segment['old_logprobs'] != [None] * len(prompt) + call['selected_logprobs']):
                        raise ValueError('Prepared original actions/observations/behavior changed')
                    call['resum_segment_index'] = segment['resum_segment_index']
                item.update(plan(calls), reward=int(raw['verification']['resolved']),
                    source_sha256={str(result): sha(result), str(source): sha(source)})
        episodes.append(item)
    return {'schema_version': 1, 'kind': 'exact_prefix_chain_saved_CPU_plan_v1',
        'manifest': {'path': str(manifest_path), 'sha256': sha(manifest_path)},
        'canonical_prepared_rollouts': {'path': str(prepared_path), 'sha256': sha(prepared_path)},
        'producer': {'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)},
        'planned_original_attempts': 6, 'all_original_attempts_preserved': True, 'episodes': episodes,
        'scope': 'Saved immutable completed call streams only; pending original attempts retained explicitly',
        'GPU_launch_performed': False, 'HTTP_requests': 0, 'optimizer_admission': False,
        'training_qualification': 'none; after first working update, exact same-group/hardware benchmark and export/resume verification required'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--prepared-rollouts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    artifact = saved_manifest(args.manifest, args.prepared_rollouts)
    with args.output.open('x') as stream:
        json.dump(artifact, stream, allow_nan=False); stream.write('\n')
    print(json.dumps([{key: item[key] for key in ('index', 'status', 'original_calls', 'exact_prefix_edges',
        'maximal_chains', 'longest_chain_calls', 'causal_position_reduction_fraction') if key in item} for item in artifact['episodes']]))
