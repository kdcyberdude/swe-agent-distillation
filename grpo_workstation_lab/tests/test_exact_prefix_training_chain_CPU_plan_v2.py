"""Focused synthetic CPU coverage, exact-prefix refusal and objective checks."""
import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import exact_prefix_training_chain_CPU_plan_v2 as planner


def fixture():
    records, current, denominators, advantages = [], {}, {}, {}
    for i in range(6):
        rollout = {'task_id': 'synthetic-test', 'rollout_id': f'attempt-{i}',
            'policy_version': 'base', 'policy_base': 'qat', 'policy_precision': 'quantized',
            'policy_checkpoint': 'exact-checkpoint', 'base_checkpoint_sha256': 'a' * 64,
            'segments': [{'input_ids': [10, 11, 12], 'action_mask': [False, False, True],
                'old_logprobs': [None, None, -2.0], 'resum_segment_index': 0},
                {'input_ids': [10, 11, 12, 99, 98, 13, 14],
                 'action_mask': [False] * 5 + [True, True],
                 'old_logprobs': [None] * 5 + [-3.0, -4.0], 'resum_segment_index': 0}],
            'request_token_counts': [{'input_tokens': 2, 'output_tokens': 1},
                                     {'input_tokens': 5, 'output_tokens': 2}]}
        records.append(rollout)
        current[(rollout['rollout_id'], 0)] = [-2.1]
        current[(rollout['rollout_id'], 1)] = [-3.1, -3.9]
        denominators[(rollout['task_id'], rollout['rollout_id'], 0)] = 3
        advantages[(rollout['task_id'], rollout['rollout_id'])] = (-1.) ** i
    return records, current, denominators, 6, advantages


class ExactTrainingChainChecks(unittest.TestCase):
    def test_every_original_action_score_and_final_token_context_preserved(self):
        inputs = fixture(); before = copy.deepcopy(inputs)
        result = planner.plan(*inputs)
        self.assertEqual(inputs, before)
        self.assertEqual((result['original_calls'], result['original_actions'], len(result['chains'])), (12, 18, 6))
        covered = []
        for chain, rollout in zip(result['chains'], inputs[0], strict=True):
            self.assertEqual(chain['input_ids'], rollout['segments'][-1]['input_ids'])
            self.assertEqual(chain['action_positions'], [2, 5, 6])
            for item in chain['call_slices']:
                key = (chain['rollout_id'], item['episode_segment_index'])
                covered.append(key)
                self.assertEqual(item['current_native_logprobs'], inputs[1][key])
                self.assertEqual(item['compaction_action_count'], 3)
                self.assertEqual(item['compaction_count'], 6)
        self.assertEqual(set(covered), set(inputs[1])); self.assertEqual(len(covered), len(inputs[1]))

    def test_tool_and_prompt_tokens_never_enter_sparse_action_union(self):
        result = planner.plan(*fixture())
        for chain in result['chains']:
            self.assertTrue(set(chain['action_positions']).isdisjoint({0, 1, 3, 4}))
            self.assertEqual([chain['input_ids'][i] for i in chain['action_positions']], [12, 13, 14])

    def test_compaction_boundary_stops_merge_and_keeps_original_denominators(self):
        records, current, denom, count, advantages = fixture()
        records[0]['segments'][1]['resum_segment_index'] = 1
        denom[('synthetic-test', 'attempt-0', 0)] = 1
        denom[('synthetic-test', 'attempt-0', 1)] = 2
        result = planner.plan(records, current, denom, count + 1, advantages)
        self.assertEqual(len(result['chains']), 7)
        self.assertEqual([chain['resum_segment_index'] for chain in result['chains'][:2]], [0, 1])
        self.assertEqual([chain['call_slices'][0]['compaction_action_count'] for chain in result['chains'][:2]], [1, 2])

    def test_changed_prompt_or_policy_refuses_exact_merge(self):
        inputs = fixture(); inputs[0][0]['segments'][1]['input_ids'][0] = 20
        self.assertEqual(len(planner.plan(*inputs)['chains']), 7)
        prior = {'scope': ('task', 'attempt', 0, 'base'), 'input_ids': [1, 2]}
        next_call = {'scope': prior['scope'], 'input_ids': [1, 2, 99, 3], 'prompt_tokens': 3}
        self.assertTrue(planner._can_extend(prior, next_call))
        self.assertFalse(planner._can_extend(prior, {**next_call, 'scope': ('task', 'attempt', 0, 'updated')}))

    def test_native_map_or_interval_denominator_omission_is_rejected(self):
        inputs = fixture(); del inputs[1][('attempt-5', 1)]
        with self.assertRaisesRegex(ValueError, 'CURRENT value'):
            planner.plan(*inputs)
        inputs = fixture(); inputs[2][('synthetic-test', 'attempt-0', 0)] = 2
        with self.assertRaisesRegex(ValueError, 'denominators'):
            planner.plan(*inputs)

    def test_original_clipped_objective_weights_survive_sparse_slices(self):
        inputs = fixture(); result = planner.plan(*inputs)
        def loss(old, current, advantage, denom):
            terms = []
            for behavior, native in zip(old, current, strict=True):
                ratio = math.exp(max(-20., min(20., native - behavior)))
                terms.append(-min(ratio * advantage, min(1.2, max(.8, ratio)) * advantage))
            return sum(terms) / (denom * inputs[3])
        original = sum(loss(segment['old_logprobs'][request['input_tokens']:],
            inputs[1][(rollout['rollout_id'], index)],
            inputs[4][(rollout['task_id'], rollout['rollout_id'])],
            inputs[2][(rollout['task_id'], rollout['rollout_id'], segment['resum_segment_index'])])
            for rollout in inputs[0] for index, (segment, request) in
            enumerate(zip(rollout['segments'], rollout['request_token_counts'], strict=True)))
        planned = sum(loss(item['old_logprobs'], item['current_native_logprobs'],
            item['advantage'], item['compaction_action_count'])
            for chain in result['chains'] for item in chain['call_slices'])
        self.assertEqual(planned, original)


if __name__ == '__main__':
    unittest.main()
