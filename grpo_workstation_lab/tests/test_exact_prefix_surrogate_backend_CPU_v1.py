"""Causal toy checks; no BF16/full-model/FSDP gradient qualification."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import exact_prefix_training_chain_CPU_plan_v2 as planner
import exact_prefix_surrogate_backend_CPU_v1 as candidate
from test_exact_prefix_training_chain_CPU_plan_v2 import fixture
from resum_training import selected_logprobs, clipped_grpo_loss


class Head(torch.nn.Linear):
    def __init__(self):
        super().__init__(4, 128, bias=False, dtype=torch.float64)
        self.requires_grad_(False)
        self.rows = []

    def forward(self, states):
        self.rows.append(states.shape[0])
        return super().forward(states)


class CausalToy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(9)
            self.embedding = torch.nn.Embedding(128, 4, dtype=torch.float64)
            self.embedding.requires_grad_(False)
            self.adapter = torch.nn.Parameter(torch.randn(4, 4, dtype=torch.float64) * .03)
            self.lm_head = Head()
        self.config = SimpleNamespace(final_logit_softcapping=30.)
        self.calls = []

    def forward(self, ids):
        self.calls.append(ids.squeeze(0).tolist())
        values = self.embedding(ids).squeeze(0)
        total, states = values[0] * 0, []
        for value in values:
            total = total + value
            states.append(value + torch.tanh(total @ self.adapter))
        return torch.stack(states).unsqueeze(0)


def independent_calls_loss(policy, records, current, denominators, count, advantages):
    loss = None
    for rollout in records:
        for index, segment in enumerate(rollout['segments']):
            ids = torch.tensor(segment['input_ids'], dtype=torch.long)
            positions = torch.tensor([i for i, active in enumerate(segment['action_mask']) if active])
            hidden = policy(ids.unsqueeze(0)).squeeze(0)
            surrogate = selected_logprobs(hidden, policy.lm_head, ids, positions,
                chunk_size=128, softcap=policy.config.final_logit_softcapping)
            native = torch.tensor(current[(rollout['rollout_id'], index)], dtype=torch.float32)
            old = torch.tensor([segment['old_logprobs'][i] for i in positions.tolist()], dtype=torch.float32)
            scores = native + (surrogate - surrogate.detach())
            term = clipped_grpo_loss(scores, old, advantages[(rollout['task_id'], rollout['rollout_id'])],
                clip_epsilon=.2) / (denominators[(rollout['task_id'], rollout['rollout_id'], segment['resum_segment_index'])] * count)
            loss = term if loss is None else loss + term
    return loss


class SparseBackendChecks(unittest.TestCase):
    def compare(self, inputs):
        plan = planner.plan(*inputs)
        baseline = CausalToy(); chained = copy.deepcopy(baseline)
        original = independent_calls_loss(baseline, *inputs)
        terms = [candidate.chain_loss(chained, chain, 'cpu') for chain in plan['chains']]
        shared = sum(terms[1:], terms[0])
        original.backward(); shared.backward()
        self.assertAlmostEqual(original.item(), shared.item(), places=6)
        torch.testing.assert_close(baseline.adapter.grad, chained.adapter.grad, rtol=1e-10, atol=1e-10)
        self.assertEqual(baseline.lm_head.rows, chained.lm_head.rows)
        self.assertEqual(len(baseline.calls), plan['original_calls'])
        self.assertEqual(len(chained.calls), plan['maximal_exact_chains'])
        self.assertTrue(all(p.grad is None for p in chained.embedding.parameters()))
        self.assertFalse(torch.cuda.is_initialized())
        return plan, chained

    def test_sparse_actions_same_native_loss_and_causal_adapter_gradient(self):
        inputs = fixture()
        # Include actual PPO clipping branches for both advantage signs.
        inputs[1][('attempt-0', 0)] = [-1.5]
        inputs[1][('attempt-1', 0)] = [-2.5]
        plan, policy = self.compare(inputs)
        self.assertEqual((plan['original_calls'], len(policy.calls)), (12, 6))
        self.assertEqual(policy.calls[0], [10, 11, 12, 99, 98, 13, 14])
        self.assertEqual(plan['chains'][0]['action_positions'], [2, 5, 6])

    def test_compaction_denominators_and_interval_boundary_keep_same_gradient(self):
        records, current, denom, count, advantages = fixture()
        records[0]['segments'][1]['resum_segment_index'] = 1
        denom[('synthetic-test', 'attempt-0', 0)] = 1
        denom[('synthetic-test', 'attempt-0', 1)] = 2
        plan, _ = self.compare((records, current, denom, count+1, advantages))
        self.assertEqual(plan['maximal_exact_chains'], 7)

    def test_changed_prompt_runs_separate_forward_and_retains_gradient(self):
        inputs = fixture(); inputs[0][0]['segments'][1]['input_ids'][0] = 20
        plan, _ = self.compare(inputs)
        self.assertEqual(plan['maximal_exact_chains'], 7)

    def test_overlap_uncovered_action_or_changed_target_refused_before_forward(self):
        chain = planner.plan(*fixture())['chains'][0]
        for mutation in ('overlap', 'uncovered', 'target', 'zero_position'):
            bad = copy.deepcopy(chain); policy = CausalToy()
            if mutation == 'overlap': bad['call_slices'][1]['action_slice'][0] = 0
            if mutation == 'uncovered': bad['call_slices'].pop()
            if mutation == 'target': bad['call_slices'][0]['original_action_token_ids'][0] = 55
            if mutation == 'zero_position': bad['action_positions'][0] = 0
            with self.assertRaises(ValueError): candidate.chain_loss(policy, bad, 'cpu')
            self.assertEqual(policy.calls, [])


if __name__ == '__main__': unittest.main()
