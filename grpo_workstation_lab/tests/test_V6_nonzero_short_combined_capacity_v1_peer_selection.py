"""Independent CPU selection/objective fixtures; no actual capacity admission."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import V6_nonzero_short_combined_capacity_comparison_v1 as comparison


class IndependentSelection(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.learner = comparison.learner
        Segment, Rollout = self.learner.old.resum.Segment, self.learner.old.resum.Rollout
        flat = []
        for index in range(24):
            rank, ordinal = index % 6, index // 6
            length = (30, 30, 20, 25)[ordinal]
            actions = ((9, 9, 4, 1) if rank % 2 == 0 else (4, 5, 9, 1))[ordinal]
            mask = (False,) * (length - actions) + (True,) * actions
            flat.append(Segment(tuple(range(length)), mask,
                tuple(-1.1 if active else None for active in mask), ordinal // 2))
        self.rollouts = [Rollout('CPU_fixture_task', 'CPU_fixture_rollout%d' % index,
            'native-p2', 'CPU_fixture_base', 'quantized', '1' * 64, '2' * 64,
            float(index % 2), 'grader:CPU_fixture_only', tuple(flat[index * 4:(index + 1) * 4]))
            for index in range(6)]
        self.advantages = {(item.task_id, item.rollout_id): (-1. if index % 2 else 1.)
            for index, item in enumerate(self.rollouts)}

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_original_ownership_first_ties_dedup_and_exact_two_round_padding(self):
        selected = []
        for rank in range(6):
            original = self.learner.serialized_segment_schedule(self.rollouts,
                self.advantages, rank=rank, world_size=6)
            schedule = comparison.selected_schedule(self.rollouts, self.advantages, rank)
            self.assertEqual(len(schedule), 2)
            self.assertIs(schedule[0][1], original[0][1])  # First maximum-length tie.
            self.assertEqual(sum(bool(item[3]) for item in schedule), 1 if rank % 2 == 0 else 2)
            if rank % 2:
                self.assertIs(schedule[1][1], original[2][1])
            else:
                padding = schedule[1]
                self.assertFalse(padding[3])
                self.assertEqual(padding[2], 0.)
                self.assertEqual(padding[1].action_mask, (False, True))
                self.assertEqual(padding[1].old_logprobs, (None, 0.))
                self.assertIsNone(self.learner.call_key(padding[0], padding[1]))
            for rollout, segment, _, real in schedule:
                if real:
                    self.assertTrue(any(segment is item[1] and item[3] for item in original))
                    selected.append(self.learner.call_key(rollout, segment))
        self.assertEqual(len(selected), 9)
        self.assertEqual(len(set(selected)), 9)
        self.assertEqual(comparison.selected_keys({'rollouts': self.rollouts,
            'advantages': self.advantages}), set(selected))

    def test_selection_is_independent_of_rewards_and_advantage_sign(self):
        first = comparison.selected_keys({'rollouts': self.rollouts, 'advantages': self.advantages})
        for multiplier in (0., -10., 23.):
            changed = {key: value * multiplier for key, value in self.advantages.items()}
            self.assertEqual(comparison.selected_keys({'rollouts': self.rollouts,
                'advantages': changed}), first)
        alternate = [SimpleNamespace(**{**item.__dict__, 'reward': 1. - item.reward}) for item in self.rollouts]
        self.assertEqual(comparison.selected_keys({'rollouts': alternate,
            'advantages': self.advantages}), first)

    def test_real_native_term_uses_complete_interval_denominator_and_pad_omits_native(self):
        denominators, intervals = self.learner.old.resum.compaction_denominators(self.rollouts)
        schedule = comparison.selected_schedule(self.rollouts, self.advantages, 0)
        rollout, segment, advantage, _ = schedule[0]
        key = self.learner.call_key(rollout, segment)
        native = [-1.25] * segment.action_count
        policy = SimpleNamespace(lm_head=None, config=SimpleNamespace(final_logit_softcapping=30.))
        class Policy:
            lm_head, config = policy.lm_head, policy.config
            def __call__(self, ids): return torch.zeros((*ids.shape, 1), dtype=torch.float32)
        captured = {}
        def surrogate(hidden, head, ids, positions, **kwargs):
            self.assertEqual(kwargs['chunk_size'], 128)
            scores = torch.full((positions.numel(),), -3., dtype=torch.float32, requires_grad=True)
            captured['scores'] = scores
            return scores
        group = {'denominators': denominators, 'interval_count': intervals}
        with patch.object(self.learner, '_GROUP', group), \
            patch.object(self.learner, '_NATIVE_VALUES', {key: native}), \
            patch.object(self.learner.old.resum, 'selected_logprobs', side_effect=surrogate):
            actual = self.learner.paper_segment_loss(Policy(), rollout, segment, advantage, torch.device('cpu'))
            behavior = torch.tensor([value for value, active in zip(segment.old_logprobs,
                segment.action_mask) if active], dtype=torch.float32)
            denominator = denominators[(rollout.task_id, rollout.rollout_id, segment.resum_segment_index)]
            expected = self.learner.old.resum.clipped_grpo_loss(torch.tensor(native, dtype=torch.float32),
                behavior, advantage, clip_epsilon=.2) / (denominator * intervals)
            self.assertTrue(torch.equal(actual.detach(), expected))
            self.assertGreater(denominator, segment.action_count)
            padding_rollout, padding_segment, padding_advantage, _ = schedule[1]
            with patch.object(self.learner, 'native_score_tensor', side_effect=AssertionError('Padding cannot read native map')):
                zero = self.learner.paper_segment_loss(Policy(), padding_rollout, padding_segment,
                    padding_advantage, torch.device('cpu'))
                self.assertEqual(zero.item(), 0.)
                zero.backward()
                self.assertEqual(torch.count_nonzero(captured['scores'].grad).item(), 0)
        self.assertEqual(group['denominators'], denominators)
        self.assertEqual(group['interval_count'], intervals)


if __name__ == '__main__':
    unittest.main()
