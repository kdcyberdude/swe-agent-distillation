"""CPU fixture for the pinned ms-swift GRPO override signatures and reduction."""

import math
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab" / "adapters"))
sys.path.insert(0, str(ROOT / "benchmarks"))
from ms_swift_contract import MSContractMixin, population_advantages
import resum_training as reference


class UpstreamPostprocessFixture:
    """The relevant assignment/broadcast in pinned GRPOTrainer._postprocess_batch."""

    def _postprocess_batch(self, samples, batches):
        values = self._compute_advantages(samples, self._rewards_per_func, batches)
        for sample, value in zip(samples, values):
            sample.advantages = value
        batch = batches[0]["grpo_batch"]
        batch.advantages = values[:, None].expand_as(batch.completion_mask).clone()


class FixtureTrainer(MSContractMixin, UpstreamPostprocessFixture):
    def __init__(self, rewards):
        self.num_generations = 6
        self.beta = 0
        self.advantage_estimator = "grpo"
        self.reward_weights = torch.ones(1)
        self._rewards_per_func = torch.tensor(rewards, dtype=torch.float32)[:, None]
        self.accelerator = SimpleNamespace(num_processes=1)
        self.args = SimpleNamespace(gradient_accumulation_steps=1)
        self.num_iterations = 1
        self.loss_type = "grpo"
        self.dynamic_num_samples = True


class MSContractTest(unittest.TestCase):
    def test_uneven_segments_match_lab_reference_loss_and_gradients(self):
        counts = (3, 1, 2, 1, 1, 1)
        rewards = (1, 0, 1, 0, 0, 0)
        samples = [SimpleNamespace(prompt_id="task", request_id=str(i))
                   for i, count in enumerate(counts) for _ in range(count)]
        values = [reward for reward, count in zip(rewards, counts) for _ in range(count)]
        trainer = FixtureTrainer(values)
        mask = torch.zeros((len(samples), 4), dtype=torch.float32)
        for row in range(len(samples)):
            mask[row, :1 + row % 4] = 1
        batch = SimpleNamespace(completion_mask=mask, advantages=None)
        trainer._postprocess_batch(samples, [{"grpo_batch": batch}])

        # Match the lab's population-standardized episode advantages.
        rollouts = [SimpleNamespace(task_id="task", rollout_id=str(i), reward=float(reward))
                    for i, reward in enumerate(rewards)]
        expected_advantages = reference.rollout_advantages(rollouts)
        raw = population_advantages(samples, trainer._rewards_per_func, trainer.reward_weights)
        for sample, advantage in zip(samples, raw):
            self.assertAlmostEqual(advantage.item(), expected_advantages[("task", sample.request_id)], places=6)

        new_logps = torch.nn.Parameter(torch.full(mask.shape, -0.95))
        old_logps = torch.full(mask.shape, -1.0)
        ratio = (new_logps - old_logps).exp()
        clipped = ratio.clamp(0.8, 1.2)
        per_token = -torch.minimum(ratio * batch.advantages, clipped * batch.advantages)
        upstream_reduction = ((per_token * mask).sum(1) / mask.sum(1)).mean()
        upstream_grad = torch.autograd.grad(upstream_reduction, new_logps, retain_graph=True)[0]

        expected = new_logps.sum() * 0
        for episode in range(6):
            rows = [i for i, sample in enumerate(samples) if sample.request_id == str(episode)]
            valid = mask[rows].bool()
            expected = expected + reference.clipped_grpo_loss(
                new_logps[rows][valid], old_logps[rows][valid],
                expected_advantages[("task", str(episode))], clip_epsilon=.2,
            ) / (6 * valid.sum())
        expected_grad = torch.autograd.grad(expected, new_logps)[0]
        self.assertTrue(math.isclose(upstream_reduction.item(), expected.item(), abs_tol=1e-6))
        self.assertTrue(torch.allclose(upstream_grad, expected_grad, atol=1e-7, rtol=0))

    def test_zero_variance_and_request_validation(self):
        samples = [SimpleNamespace(prompt_id="task", request_id=str(i)) for i in range(6)]
        rewards = torch.ones((6, 1))
        self.assertEqual(population_advantages(samples, rewards, torch.ones(1)).tolist(), [0.] * 6)
        samples[1].request_id = "0"
        with self.assertRaisesRegex(ValueError, "six distinct"):
            population_advantages(samples, rewards, torch.ones(1))


if __name__ == "__main__":
    unittest.main()
