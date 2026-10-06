"""Independent CPU scalar and autograd reference for the proposed K=6 surrogate.

This tests arithmetic only. The rows below are synthetic, with no task, capture,
behavior-density, context, or optimizer provenance.
"""

import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
import resum_training as resum


def _advantages(rewards):
    mean = sum(rewards) / 6
    std = math.sqrt(sum((reward - mean) ** 2 for reward in rewards) / 6)
    return [(reward - mean) / std if std else 0.0 for reward in rewards]


def _reference(target, behavior, advantage, action_count):
    """Piecewise min surrogate and derivative, independent of torch autograd."""
    delta = target - behavior
    ratio = math.exp(max(-20.0, min(20.0, delta)))
    clipped = min(1.2, max(0.8, ratio))
    value = -min(ratio * advantage, clipped * advantage) / (6 * action_count)
    active = ((advantage > 0 and ratio < 1.2)
              or (advantage < 0 and ratio > 0.8))
    derivative = (-advantage * ratio / (6 * action_count)
                  if active and -20 < delta < 20 else 0.0)
    return value, derivative


def _rows():
    # Roles and ratios intentionally cross both clipping boundaries. Masked
    # context includes tool text and both frozen-summary positions.
    ratio_sets = [
        [1.4, 0.7, 1.1],
        [0.6, 1.4, 0.9, 1.0],
        [0.8, 1.2],
        [1.0, 0.95, 1.05, 0.75, 1.25],
        [1.3, 0.7, 1.0, 1.1, 0.9, 1.2],
        [0.85, 1.15, 1.0],
    ]
    result = []
    for ratios in ratio_sets:
        rows = [("prompt", -2.0, -2.0), ("tool", -2.0, -1.0),
                ("summary_copy", -1.0, -2.0)]
        for ratio in ratios:
            rows.append(("actor", -2.0, -2.0 + math.log(ratio)))
        rows.append(("summary_generated", -2.0, -1.0))
        result.append(rows)
    return result


def _actual_and_reference(rewards, *, split):
    rows_by_episode = _rows()
    flat = [row for episode in rows_by_episode for row in episode]
    target = torch.tensor([row[2] for row in flat], dtype=torch.float32,
                          requires_grad=True)
    behavior = torch.tensor([row[1] for row in flat], dtype=torch.float32,
                            requires_grad=True)
    expected_gradient = [0.0] * len(flat)
    expected_loss = 0.0
    actual_loss = target.sum() * 0.0
    advantages = _advantages(rewards)
    offset = 0
    for episode, advantage in zip(rows_by_episode, advantages):
        action_positions = [offset + i for i, row in enumerate(episode)
                            if row[0] == "actor"]
        action_count = len(action_positions)
        chunks = ([action_positions[:1], action_positions[1:]] if split
                  else [action_positions])
        for chunk in chunks:
            selected = torch.tensor(chunk, dtype=torch.long)
            actual_loss = actual_loss + resum.clipped_grpo_loss(
                target.index_select(0, selected),
                behavior.detach().index_select(0, selected),
                advantage, clip_epsilon=0.2) / (action_count * 6)
        for position in action_positions:
            value, derivative = _reference(float(target[position].detach()),
                                           float(behavior[position].detach()),
                                           advantage, action_count)
            expected_loss += value
            expected_gradient[position] = derivative
        offset += len(episode)
    actual_loss.backward()
    return actual_loss.item(), target.grad.tolist(), behavior.grad, expected_loss, expected_gradient


def test_six_episode_scalar_gradient_masks_and_split_invariance():
    rewards = [1, 0, 1, 0, 0, 0]
    rollouts = [SimpleNamespace(task_id="same-task", rollout_id=str(i), reward=reward)
                for i, reward in enumerate(rewards)]
    actual_advantages = resum.rollout_advantages(rollouts)
    for i, expected in enumerate(_advantages(rewards)):
        assert actual_advantages[("same-task", str(i))] == pytest.approx(expected)
    unsplit = _actual_and_reference(rewards, split=False)
    split = _actual_and_reference(rewards, split=True)
    for actual, gradients, behavior_gradient, expected, expected_gradients in (unsplit, split):
        assert actual == pytest.approx(expected, rel=1e-5, abs=1e-6)
        assert gradients == pytest.approx(expected_gradients, rel=1e-5, abs=1e-6)
        assert behavior_gradient is None
    assert split[0] == pytest.approx(unsplit[0], rel=1e-6, abs=1e-6)
    assert split[1] == pytest.approx(unsplit[1], rel=1e-6, abs=1e-6)
    assert any(gradient == 0 for gradient in unsplit[1])
    assert any(gradient > 0 for gradient in unsplit[1])
    assert any(gradient < 0 for gradient in unsplit[1])


def test_zero_variance_six_episode_gradient_is_zero():
    actual, gradients, behavior_gradient, expected, expected_gradients = (
        _actual_and_reference([1] * 6, split=True))
    assert actual == expected == 0
    assert gradients == expected_gradients == [0.0] * len(gradients)
    assert behavior_gradient is None
    rollouts = [SimpleNamespace(task_id="same-task", rollout_id=str(i), reward=1)
                for i in range(6)]
    assert set(resum.rollout_advantages(rollouts).values()) == {0.0}


@pytest.mark.parametrize("delta,advantage", [(21.0, 1.0), (-21.0, 1.0),
                                             (21.0, -1.0), (-21.0, -1.0)])
def test_twenty_logratio_clamp_has_independent_finite_reference(delta, advantage):
    behavior_value = -22.0 if delta > 0 else -1.0
    target_value = behavior_value + delta
    target = torch.tensor([target_value], requires_grad=True)
    behavior = torch.tensor([behavior_value], requires_grad=True)
    actual = resum.clipped_grpo_loss(target, behavior.detach(), advantage,
                                     clip_epsilon=0.2) / 6
    actual.backward()
    expected, expected_gradient = _reference(target_value, behavior_value,
                                              advantage, 1)
    assert math.isfinite(actual.item())
    assert actual.item() == pytest.approx(expected, rel=1e-5, abs=1e-6)
    assert target.grad.item() == expected_gradient == 0
    assert behavior.grad is None


def test_segment_loss_selects_only_action_positions_and_uses_original_episode_denominator():
    class TinyModel:
        config = SimpleNamespace(final_logit_softcapping=None)
        lm_head = object()

        def __init__(self):
            self.scores = torch.tensor([-1.0, -2.0, -2.0, -3.0, -2.0],
                                       requires_grad=True)

        def __call__(self, ids):
            return self.scores.unsqueeze(0).unsqueeze(-1)

    segment = resum.Segment.from_dict({
        "input_ids": [11, 12, 13, 14, 15],
        "action_mask": [False, True, False, False, True],
        "old_logprobs": [None, -2.0, None, None, -2.0],
    })
    model = TinyModel()

    def selected(hidden, head, ids, positions, *, chunk_size, softcap):
        assert positions.tolist() == [1, 4]
        return hidden.index_select(0, positions).squeeze(-1)

    with patch.object(resum, "selected_logprobs", selected):
        loss = resum.segment_loss(model, segment, 1.0,
                                  compaction_action_count=7, compaction_count=6,
                                  chunk_size=2, clip_epsilon=0.2,
                                  device=torch.device("cpu"))
    loss.backward()
    assert loss.item() == pytest.approx(-2 / 42)
    assert model.scores.grad.tolist() == pytest.approx([0, -1 / 42, 0, 0, -1 / 42])


def test_seven_segments_on_six_ranks_add_only_zero_advantage_padding():
    short = resum.Segment.from_dict({"input_ids": [1, 2],
                                     "action_mask": [False, True],
                                     "old_logprobs": [None, -2.0]})
    long = resum.Segment.from_dict({"input_ids": [1, 2, 3],
                                    "action_mask": [False, True, True],
                                    "old_logprobs": [None, -2.0, -2.0]})
    rollouts = [SimpleNamespace(task_id="same-task", rollout_id=str(i),
                                segments=(long, short) if i == 0 else (long,))
                for i in range(6)]
    advantages = {("same-task", str(i)): float(i - 2) for i in range(6)}
    scheduled = [entry for rank in range(6)
                 for entry in resum.segment_schedule(rollouts, advantages,
                                                     rank=rank, world_size=6,
                                                     shortest_padding=True)]
    assert sum(real for _, _, _, real in scheduled) == 7
    padding = [(segment, advantage) for _, segment, advantage, real in scheduled if not real]
    assert len(padding) == 5
    assert all(segment is short and advantage == 0 for segment, advantage in padding)
    padded_logprob = torch.tensor([-2.0], requires_grad=True)
    padded_loss = resum.clipped_grpo_loss(padded_logprob,
                                          torch.tensor([-2.0]),
                                          padding[0][1], clip_epsilon=0.2)
    padded_loss.backward()
    assert padded_loss.item() == padded_logprob.grad.item() == 0
