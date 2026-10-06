"""CPU reference checks for the six-episode diagnostic objective and base guards."""

import math
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import qat_full_update as qat


class ActivationStorageTest(unittest.TestCase):
    def test_default_and_explicit_cpu_configuration(self):
        argv = ["qat_full_update.py", "--rollouts", "rollouts.json", "--provenance", "proof.json",
                "--output", "checkpoint", "--policy-version", "base",
                "--next-policy-version", "step-1", "--base-sha256", "a" * 64]
        with mock.patch.object(qat, "update") as update, mock.patch.object(sys, "argv", argv):
            qat.main()
            self.assertEqual(update.call_args.args[0].activation_storage, "gpu")
        with mock.patch.object(qat, "update") as update, mock.patch.object(
                sys, "argv", argv + ["--activation-storage", "cpu"]):
            qat.main()
            self.assertEqual(update.call_args.args[0].activation_storage, "cpu")

    def test_gpu_context_does_not_call_cpu_offload(self):
        import torch

        with mock.patch.object(torch.autograd.graph, "save_on_cpu") as save_on_cpu:
            with qat.activation_storage_context("gpu"):
                pass
            save_on_cpu.assert_not_called()
            with qat.activation_storage_context("cpu"):
                pass
            save_on_cpu.assert_called_once_with(pin_memory=False)
        with self.assertRaises(ValueError):
            qat.activation_storage_context("unknown")


class ObjectiveTest(unittest.TestCase):
    def test_selected_logprob_applies_gemma_softcap_before_normalization(self):
        import torch

        hidden = torch.tensor([[1., 0.], [0., 1.]])
        head = torch.nn.Linear(2, 3, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[80., 0.], [0., 40.], [-30., 0.]]))
        ids = torch.tensor([2, 1])
        selected = qat.resum.selected_logprobs(hidden, head, ids, torch.tensor([1]),
                                                chunk_size=1, softcap=30.)
        raw = head(hidden[0:1]).float()
        expected = torch.log_softmax(torch.tanh(raw / 30.) * 30., dim=-1)[0, 1]
        self.assertTrue(torch.allclose(selected[0], expected, atol=1e-6))
        self.assertFalse(torch.allclose(selected[0], torch.log_softmax(raw, dim=-1)[0, 1]))

    def test_uneven_segments_and_padding_equal_reference_gradient(self):
        import torch

        counts = (3, 1, 2, 1, 1, 1)
        rewards = (1, 0, 1, 0, 0, 0)
        rollouts = []
        logits = {}
        for episode, (count, reward) in enumerate(zip(counts, rewards)):
            segments = []
            for call in range(count):
                width = 1 + (episode + call) % 3
                segment = qat.resum.Segment(
                    (2,) + tuple(range(10, 10 + width)),
                    (False,) + (True,) * width,
                    (None,) + (-1.0,) * width,
                    call // 2)
                segments.append(segment)
                logits[id(segment)] = torch.nn.Parameter(torch.full((width,), -0.95))
            rollouts.append(qat.resum.Rollout("task", str(episode), "base", "qat", "quantized",
                                               "checkpoint", "0" * 64, float(reward), "grader", tuple(segments)))
        advantages = qat.resum.rollout_advantages(rollouts)

        def contribution(rollout, segment, advantage):
            new = logits[id(segment)]
            old = torch.full_like(new, -1.0)
            return qat.resum.clipped_grpo_loss(new, old, advantage, clip_epsilon=0.2) / (
                rollout.action_count * 6)

        reference = sum(contribution(r, s, advantages[(r.task_id, r.rollout_id)])
                        for r in rollouts for s in r.segments)
        reference_grad = torch.autograd.grad(reference, list(logits.values()), retain_graph=True)
        # FSDP's six-rank averaging is represented by dividing the summed
        # rank-local gradients by six. The updater multiplies each loss by six.
        distributed = sum(contribution(r, s, a) * 6 / 6
                          for rank in range(6)
                          for r, s, a, _ in qat.resum.segment_schedule(
                              rollouts, advantages, rank=rank, world_size=6))
        distributed_grad = torch.autograd.grad(distributed, list(logits.values()))
        self.assertTrue(math.isclose(reference.item(), distributed.item(), abs_tol=1e-7))
        for expected, actual in zip(reference_grad, distributed_grad):
            self.assertTrue(torch.allclose(expected, actual, atol=1e-7, rtol=0))

    def test_clipped_ratios_have_zero_gradient_outside_beneficial_range(self):
        import torch

        positive = torch.tensor(math.log(1.4), requires_grad=True)
        negative = torch.tensor(math.log(0.6), requires_grad=True)
        loss = (qat.resum.clipped_grpo_loss(positive[None], torch.zeros(1), 1., clip_epsilon=.2)
                + qat.resum.clipped_grpo_loss(negative[None], torch.zeros(1), -1., clip_epsilon=.2))
        loss.backward()
        self.assertEqual(positive.grad.item(), 0)
        self.assertEqual(negative.grad.item(), 0)


class FrozenBaseTest(unittest.TestCase):
    def test_sample_fingerprint_detects_change(self):
        import torch

        class Policy:
            def __init__(self):
                self.values = {name: torch.arange(12, dtype=torch.float32).to(torch.bfloat16)
                               for name in qat.FROZEN_SAMPLES}

            def state_dict(self):
                return self.values

        policy = Policy()
        before = qat.frozen_base_fingerprints(policy)
        policy.values[qat.FROZEN_SAMPLES[1]][6] += 1
        after = qat.frozen_base_fingerprints(policy)
        self.assertNotEqual(before, after)


if __name__ == "__main__":
    unittest.main()
