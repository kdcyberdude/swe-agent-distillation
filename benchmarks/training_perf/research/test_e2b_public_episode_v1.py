"""Cheap CPU checks for public-task isolation and exact training-call assembly."""
import copy
import unittest
from unittest.mock import patch

import e2b_public_episode_v1 as entry


class EpisodePreparationTests(unittest.TestCase):
    def test_protected_tasks_and_hidden_fields(self):
        public = {'instance_id': 'train', 'repo': 'repo', 'created_at': 'date',
                  'problem_statement': 'issue', 'hints_text': '', 'patch': 'hidden',
                  'test_patch': 'hidden', 'FAIL_TO_PASS': ['hidden']}
        with patch.object(entry, 'train_tasks', return_value={'train'}):
            self.assertEqual(set(entry.public_task(public)),
                             {'instance_id', 'repo', 'created_at', 'problem_statement', 'hints_text'})
            with self.assertRaises(ValueError):
                entry.public_task({**public, 'instance_id': 'test'})

    def test_exact_action_masks_and_fail_closed_identity(self):
        identity = {'policy_version': 'v0', 'policy_checkpoint': 'checkpoint', 'actor_alias': 'actor'}
        call = {'training_eligible': True, 'request_kind': 'agent', 'policy_base': entry.MODEL,
                'policy_precision': 'bf16', 'policy_version': 'v0', 'checkpoint_id': 'checkpoint',
                'served_model': 'actor', 'rollout_id': 'r0', 'prompt_token_ids': [1, 2, 3],
                'completion_token_ids': [4, 5], 'selected_logprobs': [-.1, -.2], 'segment_index': 0}
        segments, counts = entry.segments_from_calls([call], identity=identity, rollout_id='r0')
        self.assertEqual(segments, [{'input_ids': [1, 2, 3, 4, 5], 'action_mask': [False]*3+[True]*2,
                                    'old_logprobs': [None]*3+[-.1, -.2], 'resum_segment_index': 0}])
        self.assertEqual(counts, [{'input_tokens': 3, 'output_tokens': 2}])
        changes = {'policy_base': 'wrong', 'checkpoint_id': 'different', 'training_eligible': False,
                   'selected_logprobs': [float('nan'), -.2], 'segment_index': 1,
                   'prompt_token_ids': [1]*32768, 'completion_token_ids': [True, 5]}
        for key, value in changes.items():
            bad = copy.deepcopy(call)
            bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                entry.segments_from_calls([bad], identity=identity, rollout_id='r0')

    def test_no_episode_without_current_actor_proof(self):
        identity = {'base_model': entry.MODEL, 'precision': 'bf16', 'actor_alias': 'updated'}
        with self.assertRaisesRegex(ValueError, 'current frozen actor epoch'):
            entry.collect_attempt(task_id='fastapi_14301', attempt_index=0, identity=identity,
                cycle_id='test', seed=1, run_dir='/unused', endpoint='http://127.0.0.1:18080/v1',
                capture_context=lambda path: self.fail('Capture must not start'), actor_gate=lambda value: False)


if __name__ == '__main__':
    unittest.main()
