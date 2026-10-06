"""CPU checks for the fixed synthetic optimizer diagnostic fixture."""

import copy
from contextlib import nullcontext
from io import StringIO
import math
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
import qat_optimizer_probe as probe


class QATOptimizerProbeTest(unittest.TestCase):
    def test_fixture_has_six_eight_token_records_and_nonzero_advantages(self):
        rollouts = probe.fixture("0" * 64)
        self.assertEqual(len(rollouts), 6)
        self.assertEqual({r.rollout_id for r in rollouts}, {str(i) for i in range(6)})
        self.assertTrue(all(len(r.segments[0].input_ids) == 8 and r.action_count == 2
                            and r.reward_source == "synthetic" for r in rollouts))
        advantages = probe.resum.rollout_advantages(rollouts)
        self.assertEqual(len(advantages), 6)
        self.assertTrue(all(math.isfinite(value) and value != 0 for value in advantages.values()))
        self.assertAlmostEqual(sum(advantages.values()), 0)

    def test_fixture_uses_same_clipped_grpo_reduction_as_real_update(self):
        rollouts = probe.fixture("0" * 64)
        advantages = probe.resum.rollout_advantages(rollouts)
        new = torch.nn.Parameter(torch.tensor([-12.17, -6.63]))
        losses = []
        for rollout in rollouts:
            old = torch.tensor([rollout.segments[0].old_logprobs[i] for i in probe.POSITIONS])
            advantage = advantages[(rollout.task_id, rollout.rollout_id)]
            losses.append(probe.resum.clipped_grpo_loss(new, old, advantage,
                                                         clip_epsilon=0.2) / (2 * 6))
        expected = sum(losses)
        distributed_average = sum(loss * 6 for loss in losses) / 6
        self.assertTrue(torch.allclose(expected, distributed_average, atol=1e-7, rtol=0))
        expected.backward()
        self.assertTrue(bool(torch.isfinite(new.grad).all()) and bool((new.grad != 0).any()))

    def test_independent_six_rank_clipped_objective_both_advantage_signs(self):
        # Independent scalar reference: positive advantage uses min(r, 1.2),
        # negative advantage uses max(r, 0.8). Two clipped terms have zero
        # gradient; the other four exercise the unclipped derivative.
        ratios = (1.4, 1.1, 0.7, 0.6, 0.9, 1.3)
        advantages = (1., 1., 1., -1., -1., -1.)
        log_ratios = torch.tensor([math.log(r) for r in ratios], requires_grad=True)
        actual = sum(probe.resum.clipped_grpo_loss(
            log_ratios[i:i + 1], torch.zeros(1), advantages[i], clip_epsilon=.2) / 6
            for i in range(6))
        independent = -sum((min(r, 1.2) if a > 0 else -max(r, .8))
                           for r, a in zip(ratios, advantages)) / 6
        self.assertAlmostEqual(actual.item(), independent, places=6)
        actual.backward()
        expected_gradient = (0., -1.1 / 6, -.7 / 6, 0., .9 / 6, 1.3 / 6)
        for observed, expected in zip(log_ratios.grad.tolist(), expected_gradient):
            self.assertAlmostEqual(observed, expected, places=6)

    def test_lease_and_device_order_gate(self):
        env = {"QAT_LAB_GPU_LEASE": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
               "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5", "WORLD_SIZE": "6"}
        with patch.dict(os.environ, env, clear=True):
            probe.require_lease(probe.BASE)
        with patch.dict(os.environ, {**env, "CUDA_DEVICE_ORDER": "FASTEST_FIRST"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "PCI_BUS_ID"):
                probe.require_lease(probe.BASE)

    def test_no_save_on_cpu_switch_keeps_default_and_disables_hook(self):
        sentinel = nullcontext()
        with patch.object(torch.autograd.graph, "save_on_cpu", return_value=sentinel) as save:
            self.assertIs(probe.activation_storage_context(False), sentinel)
            save.assert_called_once_with(pin_memory=False)
            with probe.activation_storage_context(True):
                pass
            save.assert_called_once()
        for extra, expected in (([], False), (["--no-save-on-cpu"], True)):
            with patch.object(sys, "argv", ["probe", "--output", "/tmp/q0o2-test", *extra]), \
                    patch.object(probe, "run", return_value={"status": "cpu-test"}) as run, \
                    patch("sys.stdout", new_callable=StringIO):
                probe.main()
                self.assertEqual(run.call_args.args[0].no_save_on_cpu, expected)

    def test_optimizer_resume_state_check_detects_changed_moment(self):
        parameter = torch.nn.Parameter(torch.tensor([1., 2.]))
        optimizer = torch.optim.AdamW([parameter], lr=1e-5)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
        self.assertFalse(optimizer.state)
        self.assertEqual(scheduler.last_epoch, 0)
        parameter.sum().backward()
        optimizer.step()
        scheduler.step()
        probe.assert_first_step(optimizer, scheduler)
        saved = copy.deepcopy(optimizer.state_dict())
        fresh = torch.optim.AdamW([parameter], lr=1e-5)
        fresh.load_state_dict(saved)
        probe.assert_optimizer_restored(saved, fresh.state_dict())
        changed = copy.deepcopy(fresh.state_dict())
        changed["state"][next(iter(changed["state"]))]["exp_avg"].add_(1)
        with self.assertRaisesRegex(RuntimeError, "Optimizer state"):
            probe.assert_optimizer_restored(saved, changed)


if __name__ == "__main__":
    unittest.main()
