"""Focused fresh-prefix/sample join controls; CPU only."""
import copy
import unittest

import actor93_eager_actual_replay_binding_v1 as binding
import actor93_eager_actual_native19_world3_replay_v1 as replay
import torch


class FreshJoinTests(unittest.TestCase):
    def setUp(self):
        self.prompt, self.generated, self.scores = [2, 9], [17, 29, 31], [-1., -2., -3.]
        self.target = {'reference': {'action_index': 1}, 'label': 'fresh_target',
            'target_token_id': 44, 'prefix_ids_sha256': binding.observer.ids_sha([2, 9, 99])}
        self.selected = {'invocation_id': 'original', 'workers': [
            {'pid': 7, 'start_ticks': 8, 'gpu_uuid': 'GPU-last'}]}
        prefix = self.prompt+self.generated[:1]
        self.row = {'kind': 'actual_actor_hidden_head_row_capture_v1',
            'status': 'actual_committed_actor_sample_captured',
            'fresh_actor_arithmetic': 'eager_no_prefix_custom_ops_none_precision_casts_configured_true',
            'observer_config_sha256': 'config', 'label': 'fresh_target', 'native_request_id': 'native',
            'invocation_id': 'original', 'worker_pid': 7, 'worker_start_ticks': 8, 'uuid': 'GPU-last', 'pp_rank': 2,
            'actual_prefix_ids': prefix, 'prefix_ids_sha256': binding.observer.ids_sha(prefix),
            'prefix_tokens': 3, 'query_position': 2, 'request_prompt_tokens': 2,
            'request_prompt_sha256': binding.observer.ids_sha(self.prompt), 'target_token_id': 44,
            'sampled_token_id': 29, 'sampled_raw_logprob': -2., 'head_independent_sampled_logprob': -2.,
            'historical_prefix_ids_sha256': self.target['prefix_ids_sha256'], 'historical_prefix_equal': False,
            'actual_head_input_dtype': 'torch.bfloat16', 'optimizer_admission': False}

    def validate(self, row):
        binding.validate_capture(row, self.target, prompt=self.prompt, generated=self.generated,
            scores=self.scores, native='native', selected=self.selected, config_sha='config')

    def test_fresh_sample_and_prefix_may_differ_from_history(self):
        self.validate(self.row)
        self.assertNotEqual(self.row['sampled_token_id'], self.target['target_token_id'])
        self.assertFalse(self.row['historical_prefix_equal'])

    def test_actual_prefix_sample_score_and_owner_tampering_rejected(self):
        for key, value in [('actual_prefix_ids', [2, 9, 99]), ('sampled_token_id', 44),
            ('sampled_raw_logprob', -1.9), ('worker_start_ticks', 9), ('native_request_id', 'other')]:
            row = copy.deepcopy(self.row); row[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): self.validate(row)

    def test_no_cuda_and_unchanged_factory_scope(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.assertEqual(replay.factory.__name__, 'qat_bf16_recomputed_policy_v19')
        self.assertEqual(replay.cases.THRESHOLDS, {'mean_abs': .02, 'max_abs': .1})
        self.assertFalse(replay.cases.parity_metrics([-1.], [-1.125])['fixed_gate_passed'])


if __name__ == '__main__': unittest.main()
