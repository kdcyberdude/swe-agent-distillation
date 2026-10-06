"""Actual updater loss entry on a tiny CPU policy; no QAT/CUDA qualification."""

import copy
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import qat_full_update as updater


class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.base_layer = nn.Linear(5, 5, bias=False)
        self.lora_A = nn.Linear(5, 32, bias=False)
        self.lora_B = nn.Linear(32, 5, bias=False)

    def forward(self, x):
        return self.base_layer(x) + self.lora_B(self.lora_A(x)) * 2


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(13, 5)
        self.q_proj = Projection()
        self.v_proj = Projection()
        self.lm_head = nn.Linear(5, 13, bias=False)
        self.config = SimpleNamespace(final_logit_softcapping=30.)
        with torch.no_grad():
            self.lm_head.weight.mul_(35)
        for name, value in self.named_parameters():
            value.requires_grad_(name.endswith(("lora_A.weight", "lora_B.weight")))

    def forward(self, ids):
        x = self.embed(ids)
        return self.q_proj(x) + self.v_proj(x)


def full_logprobs(policy, ids):
    """Separate FP64 full-vocabulary reference, without updater loss helpers."""
    ids = torch.tensor(ids)
    x = F.embedding(ids, policy.embed.weight)
    hidden = torch.zeros_like(x)
    for projection in (policy.q_proj, policy.v_proj):
        base = x @ projection.base_layer.weight.T
        delta = x @ projection.lora_A.weight.T @ projection.lora_B.weight.T
        hidden = hidden + base + 2 * delta
    logits = hidden @ policy.lm_head.weight.T
    capped = 30 * torch.tanh(logits / 30)
    return capped - torch.logsumexp(capped, dim=-1, keepdim=True)


def group(policy, rewards=(1, 0, 1, 0, 0, 0)):
    rows = []
    for ordinal, count in enumerate((2, 1, 1, 1, 1, 1)):
        segments = []
        for call in range(count):
            length = 5 + (ordinal + call) % 4
            ids = tuple((ordinal + call + i) % 13 for i in range(length))
            mask = tuple(i >= 2 and i % 2 == 0 for i in range(length))
            values = full_logprobs(policy, ids).detach()
            old = tuple(float(values[i - 1, ids[i]]) - math.log((.7, .9, 1.1, 1.3)[(ordinal + i) % 4])
                        if active else None for i, active in enumerate(mask))
            segments.append(updater.resum.Segment(ids, mask, old, call))
        rows.append(updater.resum.Rollout("fixture", str(ordinal), "base", "fixture", "fixture",
                                        "fixture", "a" * 64, rewards[ordinal], "fixture", tuple(segments)))
    return rows


def reference(policy, rollouts):
    rewards = [r.reward for r in rollouts]
    mean = sum(rewards) / 6
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / 6)
    loss = next(policy.parameters()).sum() * 0
    for rollout in rollouts:
        advantage = (rollout.reward - mean) / std if std else 0.
        denominator = 6 * sum(sum(s.action_mask) for s in rollout.segments)
        for segment in rollout.segments:
            logp = full_logprobs(policy, segment.input_ids)
            for i, active in enumerate(segment.action_mask):
                if active:
                    ratio = (logp[i - 1, segment.input_ids[i]] - segment.old_logprobs[i]).exp()
                    clipped = min(1.2, max(.8, float(ratio.detach())))
                    if float(ratio.detach()) * advantage <= clipped * advantage:
                        loss = loss - ratio * advantage / denominator
                    else:
                        loss = loss - clipped * advantage / denominator
    return loss


class LossEntryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.assertFalse(torch.cuda.is_initialized())
        torch.manual_seed(2026093015)
        self.policy = TinyPolicy()
        self.expected_policy = copy.deepcopy(self.policy).double()
        self.rollouts = group(self.expected_policy)

    def compare_gradients(self, actual, expected):
        self.assertAlmostEqual(actual.item(), expected.item(), delta=2e-6)
        actual.backward()
        expected.backward()
        nonzero = False
        for (name, value), (_, reference_value) in zip(self.policy.named_parameters(), self.expected_policy.named_parameters()):
            if value.requires_grad:
                nonzero |= bool(value.grad.abs().max() > 0)
                self.assertTrue(torch.allclose(value.grad.double(), reference_value.grad, atol=3e-5, rtol=3e-5), name)
            else:
                self.assertIsNone(value.grad, name)
        self.assertTrue(nonzero)
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_segment_entry_matches_full_vocab_scalar_and_lora_gradients(self):
        advantages = updater.resum.rollout_advantages(self.rollouts)
        actual = sum(updater.episode_segment_loss(self.policy, r, s, advantages[(r.task_id, r.rollout_id)], "cpu")
                     for r in self.rollouts for s in r.segments)
        self.compare_gradients(actual, reference(self.expected_policy, self.rollouts))

    def test_actual_entry_six_rank_schedule_with_five_padding_slots(self):
        advantages = updater.resum.rollout_advantages(self.rollouts)
        scheduled = [updater.resum.segment_schedule(self.rollouts, advantages, rank=rank, world_size=6)
                     for rank in range(6)]
        self.assertEqual(sum(not real for schedule in scheduled for _, _, _, real in schedule), 5)
        # Actual segment losses and schedule; six-rank averaging remains a CPU
        # algebra check, not execution of CUDA FSDP communication or scaling.
        rank_totals = [sum(updater.episode_segment_loss(self.policy, r, s, a, "cpu") * 6
                           for r, s, a, _ in schedule) for schedule in scheduled]
        self.compare_gradients(sum(rank_totals) / 6, reference(self.expected_policy, self.rollouts))

    def test_tied_rewards_stop_update_entry_before_optimizer_or_cuda(self):
        for reward in (0, 1):
            with self.subTest(reward=reward), tempfile.TemporaryDirectory() as directory:
                args = SimpleNamespace(output=Path(directory) / "update", rollouts=Path(directory) / "rollouts.json",
                                       provenance=Path(directory) / "proof.json", base_sha256="a" * 64,
                                       base=Path(directory), policy_version="base")
                env = {"QAT_LAB_GPU_LEASE": "1", "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
                # Isolate the existing post-admission zero-variance guard. The
                # mocked admission is never written and cannot authorize work.
                with mock.patch.dict(os.environ, env), mock.patch.object(updater, "verify_preparation"), \
                        mock.patch.object(updater, "plan_full_model"), \
                        mock.patch.object(updater, "validate_rollouts", return_value=group(self.expected_policy, (reward,) * 6)), \
                        mock.patch.object(torch.cuda, "is_available") as cuda, \
                        mock.patch.object(torch.optim, "AdamW") as optimizer, \
                        mock.patch.object(updater.resum, "make_policy") as model:
                    with self.assertRaisesRegex(ValueError, "zero GRPO advantage"):
                        updater.update(args)
                    cuda.assert_not_called()
                    optimizer.assert_not_called()
                    model.assert_not_called()
                self.assertEqual(list(Path(directory).iterdir()), [])
                self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
