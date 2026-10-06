"""Plan exact causal chains from a complete K6 and its verified native map.

This does not change the learner, run a forward, or admit an optimizer step.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


POLICY_FIELDS = ('policy_version', 'policy_base', 'policy_precision',
                 'policy_checkpoint', 'base_checkpoint_sha256')


def _can_extend(previous, call):
    return (previous['scope'] == call['scope']
        and call['prompt_tokens'] >= len(previous['input_ids'])
        and call['input_ids'][:len(previous['input_ids'])] == previous['input_ids'])


def plan(records, native_values, denominators, interval_count, advantages):
    """Consume the exact maps already validated by native learner V3."""
    if (len(records) != 6 or len({r['rollout_id'] for r in records}) != 6
        or len({r['task_id'] for r in records}) != 1):
        raise ValueError('All six original independent same-task attempts required')
    calls, counts = [], {}
    for rollout in records:
        policy = {name: rollout[name] for name in POLICY_FIELDS}
        if len(rollout['request_token_counts']) != len(rollout['segments']):
            raise ValueError('Exact original request counts required')
        for index, (segment, request) in enumerate(zip(rollout['segments'], rollout['request_token_counts'], strict=True)):
            ids, mask, old = segment['input_ids'], segment['action_mask'], segment['old_logprobs']
            prompt, generated = request['input_tokens'], request['output_tokens']
            if (type(prompt) is not int or type(generated) is not int or prompt < 1 or generated < 1
                or len(ids) != prompt + generated or len(ids) > 32768 or len(old) != len(ids)
                or mask != [False] * prompt + [True] * generated or any(type(x) is not bool for x in mask)
                or any(type(x) is not int or x < 0 for x in ids)
                or any(x is not None for x in old[:prompt])
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in old[prompt:])):
                raise ValueError('Original tokens, tool mask, behavior scores and request counts must agree')
            key = (rollout['rollout_id'], index)
            current = native_values.get(key)
            if (current is None or len(current) != generated
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in current)):
                raise ValueError('Every original action needs its verified native CURRENT value')
            interval = (rollout['task_id'], rollout['rollout_id'], segment['resum_segment_index'])
            counts[interval] = counts.get(interval, 0) + generated
            calls.append({'scope': (*interval, *(policy[name] for name in POLICY_FIELDS)),
                'task_id': rollout['task_id'], 'rollout_id': rollout['rollout_id'], 'policy': policy,
                'resum_segment_index': segment['resum_segment_index'], 'episode_segment_index': index,
                'interval': interval, 'input_ids': list(ids), 'prompt_tokens': prompt,
                'positions': list(range(prompt, len(ids))), 'old_logprobs': list(old[prompt:]),
                'current_native_logprobs': list(current)})
    expected_keys = {(call['rollout_id'], call['episode_segment_index']) for call in calls}
    if set(native_values) != expected_keys:
        raise ValueError('No original call may be missing, duplicated or substituted in the native map')
    if counts != denominators or interval_count != len(counts):
        raise ValueError('Original complete-group interval denominators must remain unchanged')
    if set(advantages) != {(r['task_id'], r['rollout_id']) for r in records}:
        raise ValueError('Original complete-group rollout advantages required')

    chains = []
    for original_index, call in enumerate(calls):
        if original_index == 0 or not _can_extend(calls[original_index - 1], call):
            chains.append({key: call[key] for key in ('task_id', 'rollout_id', 'policy', 'resum_segment_index')})
            chains[-1].update(input_ids=[], action_positions=[], call_slices=[])
        chain = chains[-1]
        start = len(chain['action_positions'])
        chain['input_ids'] = list(call['input_ids'])
        chain['action_positions'].extend(call['positions'])
        chain['call_slices'].append({'original_call_index': original_index,
            'episode_segment_index': call['episode_segment_index'],
            'action_slice': [start, len(chain['action_positions'])],
            'original_action_positions': list(call['positions']),
            'original_action_token_ids': [call['input_ids'][i] for i in call['positions']],
            'old_logprobs': list(call['old_logprobs']),
            'current_native_logprobs': list(call['current_native_logprobs']),
            'advantage': advantages[(call['task_id'], call['rollout_id'])],
            'compaction_action_count': denominators[call['interval']],
            'compaction_count': interval_count})
    covered = []
    for chain in chains:
        positions = chain['action_positions']
        if positions != sorted(set(positions)):
            raise ValueError('Original sparse action positions overlap or change order')
        for item in chain['call_slices']:
            covered.append(item['original_call_index'])
            start, end = item['action_slice']
            if (positions[start:end] != item['original_action_positions']
                or [chain['input_ids'][i] for i in positions[start:end]] != item['original_action_token_ids']):
                raise ValueError('Exact chain substituted an original action')
    if covered != list(range(len(calls))):
        raise ValueError('Every original call must occur exactly once in original order')
    original = sum(len(call['input_ids']) for call in calls)
    chained = sum(len(chain['input_ids']) for chain in chains)
    return {'schema_version': 1, 'kind': 'exact_prefix_training_chain_CPU_plan_v2',
        'original_calls': len(calls), 'original_actions': sum(counts.values()), 'chains': chains,
        'maximal_exact_chains': len(chains), 'original_causal_positions': original,
        'chained_causal_positions': chained, 'causal_position_reduction_fraction': 1 - chained / original,
        'interval_denominators': [{'task_id': key[0], 'rollout_id': key[1],
            'resum_segment_index': key[2], 'policy_token_count': count} for key, count in counts.items()],
        'nonempty_compaction_intervals': interval_count,
        'all_original_calls_and_actions_preserved': True, 'optimizer_admission': False,
        'training_gradient_qualification': False, 'end_to_end_speed_verified': False}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified_plan(prepared, provenance, native_current):
    # Import only for an actual complete plan; focused synthetic checks use no Torch.
    import resum_grpo_training_native_value_v3 as learner
    proof = json.loads(provenance.read_text())
    records = json.loads(prepared.read_text())
    rollouts = learner.validate_rollouts(prepared, records[0]['policy_version'], proof['source_model_sha256'], 32768)
    learner.verify_preparation(prepared, provenance, proof['source_model_sha256'])
    learner.verify_native_values(native_current)
    artifact = plan(records, learner._NATIVE_VALUES, learner._GROUP['denominators'],
        learner._GROUP['interval_count'], learner.old.resum.rollout_advantages(rollouts))
    artifact.update(complete_group_binding=proof['complete_group_binding'],
        inputs={name: {'path': str(path.resolve()), 'sha256': sha(path)} for name, path in
            (('prepared_rollouts', prepared), ('preparation', provenance), ('native_current', native_current))},
        producer={'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)},
        GPU_actions=0, HTTP_requests=0,
        scope='CPU plan only; unchanged V3 preparation/native gates reused, no learner or optimizer changes')
    return artifact


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--provenance', type=Path, required=True)
    parser.add_argument('--native-current', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    artifact = verified_plan(args.prepared, args.provenance, args.native_current)
    with args.output.open('x') as stream:
        json.dump(artifact, stream, allow_nan=False); stream.write('\n')
    print(json.dumps({key: artifact[key] for key in ('original_calls', 'original_actions',
        'maximal_exact_chains', 'causal_position_reduction_fraction')}))
