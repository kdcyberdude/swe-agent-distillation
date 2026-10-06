"""CPU schedule layout and actual segmented-loss gradient reference checks."""

import copy
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
from qat_serial_segment_schedule_v1 import serialized_segment_schedule
import qat_full_update as updater
import grpo_workstation_lab.tests.test_qat_loss_entry_cpu_integration_v1 as fixture


class SerialSchedule(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(2026093039)
        self.assertFalse(torch.cuda.is_initialized())
        self.policy = fixture.TinyPolicy()
        self.reference = copy.deepcopy(self.policy).double()
        self.rollouts = fixture.group(self.reference)
        self.advantages = updater.resum.rollout_advantages(self.rollouts)

    def schedules(self):
        return [serialized_segment_schedule(self.rollouts, self.advantages, rank=r, world_size=6)
            for r in range(6)]

    def test_every_real_segment_once_original_owner_and_short_zero_padding(self):
        flat = [(r, s) for r in self.rollouts for s in r.segments]
        schedules = self.schedules()
        self.assertEqual([len(x) for x in schedules], [len(flat)] * 6)
        seen = []
        for round_index in range(len(flat)):
            for rank in range(6):
                rollout, segment, advantage, real = schedules[rank][round_index]
                if real:
                    self.assertEqual(rank, round_index % 6)
                    self.assertIs(rollout, flat[round_index][0])
                    self.assertIs(segment, flat[round_index][1])
                    self.assertEqual(advantage, self.advantages[(rollout.task_id, rollout.rollout_id)])
                    seen.append((id(rollout), id(segment)))
                else:
                    self.assertEqual(len(segment.input_ids), 2)
                    self.assertEqual(segment.action_mask, (False, True))
                    self.assertEqual(segment.old_logprobs, (None, 0.))
                    self.assertEqual(advantage, 0)
            self.assertEqual(sum(schedules[r][round_index][3] for r in range(6)), 1)
        self.assertEqual(seen, [(id(r), id(s)) for r, s in flat])
        self.assertEqual(sum(not x[3] for schedule in schedules for x in schedule), 5 * len(flat))

    def test_actual_loss_and_rank_averaged_gradients_match_independent_reference(self):
        totals = [sum(updater.episode_segment_loss(self.policy, r, s, a, "cpu") * 6
            for r, s, a, _ in schedule) for schedule in self.schedules()]
        loss = sum(totals) / 6
        expected = fixture.reference(self.reference, self.rollouts)
        self.assertAlmostEqual(loss.item(), expected.item(), delta=2e-6)
        loss.backward()
        expected.backward()
        nonzero = False
        for (name, p), (other_name, q) in zip(self.policy.named_parameters(), self.reference.named_parameters()):
            self.assertEqual(name, other_name)
            if p.requires_grad:
                self.assertTrue(torch.isfinite(p.grad).all(), name)
                torch.testing.assert_close(p.grad.double(), q.grad, atol=3e-5, rtol=3e-5, msg=name)
                nonzero |= bool(p.grad.abs().max() > 0)
            else:
                self.assertIsNone(p.grad, name)
        self.assertTrue(nonzero)
        self.assertFalse(torch.cuda.is_initialized())

    def test_invalid_rank_group_or_empty_rollout_rejected(self):
        for rank, world in ((0, 5), (-1, 6), (6, 6)):
            with self.assertRaisesRegex(ValueError, "six valid ranks"):
                serialized_segment_schedule(self.rollouts, self.advantages, rank=rank, world_size=world)
        invalid = [self.rollouts[:5], [self.rollouts[0], *self.rollouts[:5]],
            [replace(self.rollouts[0], segments=()), *self.rollouts[1:]]]
        for group in invalid:
            with self.assertRaisesRegex(ValueError, "Six distinct nonempty"):
                serialized_segment_schedule(group, self.advantages, rank=0, world_size=6)


if __name__ == "__main__":
    unittest.main()
