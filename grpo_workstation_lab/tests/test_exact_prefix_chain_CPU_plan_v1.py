"""Exact causal prefix and original action mapping checks without a model."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import exact_prefix_chain_CPU_plan_v1 as planner


def call(prompt, generated, interval=0):
    return {'task_id': 'CPU-task', 'rollout_id': 'CPU-rollout', 'checkpoint_id': 'unchanged',
        'policy_version': 'base', 'segment_index': 0, 'resum_segment_index': interval, 'training_eligible': True,
        'prompt_token_ids': prompt, 'completion_token_ids': generated,
        'selected_logprobs': [-.1] * len(generated)}


class ExactPrefixes(unittest.TestCase):
    def test_maximal_exact_chain_preserves_actions_scores_and_tool_mask(self):
        calls = [call([1, 2], [3, 4]), call([1, 2, 3, 4, 9], [5, 6]), call([1, 2, 3, 0, 9], [7])]
        for index, item in enumerate(calls):
            item['segment_index'] = index  # Raw call indices do not split intervals.
        original = copy.deepcopy(calls)
        result = planner.plan(calls)
        self.assertEqual(calls, original)
        self.assertEqual(result['exact_prefix_edges'], 1)
        self.assertEqual(result['maximal_chains'], 2)
        self.assertEqual(result['original_actions'], 5)
        chain = result['chains'][0]
        self.assertEqual(chain['original_call_indices'], [0, 1])
        self.assertEqual(chain['input_ids'], [1, 2, 3, 4, 9, 5, 6])
        self.assertEqual([position for item in chain['actions'] for position in item['positions']], [2, 3, 5, 6])
        self.assertNotIn(4, [position for item in chain['actions'] for position in item['positions']])
        self.assertEqual(result['causal_positions_saved'], 4)
        self.assertFalse(result['optimizer_admission'])

    def test_changed_interval_policy_or_prefix_never_merges(self):
        first = call([1, 2], [3, 4])
        second = call([1, 2, 3, 4, 9], [5])
        for key, value in [('resum_segment_index', 1), ('policy_version', 'updated'),
                           ('prompt_token_ids', [1, 2, 0, 4, 9])]:
            changed = {**second, key: value}
            self.assertEqual(planner.plan([first, changed])['maximal_chains'], 2)


if __name__ == '__main__':
    unittest.main()
