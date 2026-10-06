"""CPU macro-round/gradient and runtime head-scope checks, no FSDP admission."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import exact_prefix_factory25_zero_step_benchmark_v1 as candidate
import exact_prefix_training_chain_CPU_plan_v2 as planner
import resum_grpo_training_native_value_v4 as learner
from test_exact_prefix_training_chain_CPU_plan_v2 import fixture
from test_exact_prefix_surrogate_backend_CPU_v1 import CausalToy, independent_calls_loss


def uneven():
    inputs = fixture()
    inputs[0][0]['segments'][1]['input_ids'][0] = 20
    inputs[4][('synthetic-test', 'attempt-1')] = 0.
    return inputs


class ExactPrefixRoundChecks(unittest.TestCase):
    def test_unequal_head_counts_tail_padding_exact_union_and_equal_round_counts(self):
        inputs = uneven(); plan = planner.plan(*inputs)
        schedules = [candidate.chain_schedule(plan, rank) for rank in range(6)]
        self.assertEqual([len(schedule) for schedule in schedules], [2] * 6)
        self.assertEqual([len(chain['call_slices']) if chain else 0 for chain in schedules[0]], [1, 2])
        self.assertEqual([sum(chain is None for chain in schedule) for schedule in schedules], [0, 1, 1, 1, 1, 1])
        keys = [(chain['rollout_id'], call['episode_segment_index']) for schedule in schedules
            for chain in schedule if chain for call in chain['call_slices']]
        self.assertEqual(len(keys), len(set(keys))); self.assertEqual(set(keys), set(inputs[1]))
        bad = copy.deepcopy(plan); bad['chains'][-1]['call_slices'][0]['original_action_token_ids'][0] = 55
        with self.assertRaises(ValueError): candidate.chain_schedule(bad, 0)

    def test_one_guard_backbone_and_backward_each_round_even_for_zero_and_padding(self):
        inputs = uneven(); plan = planner.plan(*inputs)
        baseline = CausalToy(); independent_calls_loss(baseline, *inputs).backward()
        rollouts = [learner.old.resum.Rollout.from_dict({**record, 'reward': 0., 'reward_source': 'synthetic'})
            for record in inputs[0]]
        first = rollouts[0].segments[0]
        padding = (rollouts[0], learner.old.resum.Segment(first.input_ids[:2], (False, True), (None, 0.), first.resum_segment_index))
        total = torch.zeros_like(baseline.adapter); covered = []
        for rank in range(6):
            policy = CausalToy(); events = []
            forward = policy.forward
            def observe(ids):
                result = forward(ids); events.append('forward')
                result.register_hook(lambda gradient: (events.append('backward'), gradient)[1])
                return result
            policy.forward = observe
            def finite(loss, device):
                self.assertTrue(torch.isfinite(loss)); events.append('guard')
            with patch.object(learner, '_GROUP', {'denominators': inputs[2], 'interval_count': inputs[3]}), \
                patch.object(torch.distributed, 'get_world_size', return_value=6), \
                patch.object(learner.old.resum, '_train_collective_finite_loss', side_effect=finite):
                for chain in candidate.chain_schedule(plan, rank):
                    scalar, keys = candidate.backward_round(policy, chain, padding, 'cpu')
                    self.assertTrue(__import__('math').isfinite(scalar)); covered.extend(keys)
            self.assertEqual(events, ['forward', 'guard', 'backward'] * 2)
            total += policy.adapter.grad / 6
        # The objective and world-size multiplier operate in FP32 even in this
        # FP64 toy. This checks that coefficient-rounding scale, not BF16 parity.
        torch.testing.assert_close(total, baseline.adapter.grad, rtol=1e-6, atol=3e-8)
        self.assertEqual(set(covered), set(inputs[1])); self.assertEqual(len(covered), len(inputs[1]))
        self.assertFalse(torch.cuda.is_initialized())

    def test_head_guard_refuses_separate_shard_tied_change_or_hooks(self):
        embedding = torch.nn.Embedding(128, 4, dtype=torch.bfloat16); embedding.requires_grad_(False)
        head = torch.nn.Linear(4, 128, bias=False, dtype=torch.bfloat16); head.weight = embedding.weight
        policy = torch.nn.Module(); policy.lm_head = head
        policy.text_model = torch.nn.Module(); policy.text_model.embed_tokens = embedding
        policy.text_model.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(60)])
        states = {id(module): NS(_fsdp_param_groups=[NS(mesh_info=NS(mesh=NS(size=lambda: 6)), fsdp_params=[])])
            for module in [policy, *policy.text_model.layers]}
        def state(module): return states.get(id(module))
        with patch('torch.distributed.fsdp._fully_shard._fsdp_state._get_module_fsdp_state', side_effect=state):
            self.assertEqual(candidate.require_replicated_head(policy)['FSDP_boundaries'], 61)
            states[id(head)] = NS()
            with self.assertRaisesRegex(ValueError, 'replicated tied'): candidate.require_replicated_head(policy)
            del states[id(head)]
            head.weight = torch.nn.Parameter(head.weight.clone(), requires_grad=False)
            with self.assertRaisesRegex(ValueError, 'replicated tied'): candidate.require_replicated_head(policy)
            head.weight = embedding.weight
            hook = head.register_forward_pre_hook(lambda module, args: None)
            with self.assertRaisesRegex(ValueError, 'replicated tied'): candidate.require_replicated_head(policy)
            hook.remove()
            states[id(policy)]._fsdp_param_groups[0].mesh_info.mesh.size = lambda: 3
            with self.assertRaisesRegex(ValueError, 'Six-rank mesh'): candidate.require_replicated_head(policy)

    def test_completed_zero_variance_never_loads_or_runs_policy(self):
        policy = NS(); optimizer = NS()
        self.assertEqual(candidate.run(policy, optimizer, {'zero_variance': True}, 'cpu', Path('/unused'), {}),
            {'status': 'zero_variance_skip', 'optimizer_steps': 0, 'backbone_forwards': 0})
        self.assertFalse(torch.cuda.is_initialized())

    def test_whole_API_never_steps_and_disarms_complete_group_barrier(self):
        records, native, denominators, intervals, advantages = uneven()
        records = [{**record, 'reward': index % 2, 'reward_source': 'synthetic'}
            for index, record in enumerate(records)]
        plan = planner.plan(records, native, denominators, intervals, advantages)
        rollouts = [learner.old.resum.Rollout.from_dict(record) for record in records]
        policy = CausalToy(); optimizer = torch.optim.AdamW([policy.adapter], lr=1e-5)
        optimizer.state[policy.adapter] = {'step': torch.tensor(1.), 'exp_avg': torch.zeros_like(policy.adapter),
            'exp_avg_sq': torch.ones_like(policy.adapter)}
        before_state = copy.deepcopy(optimizer.state_dict())
        def state(actual): return {'CPU_fixture_lora_B': actual.adapter.detach().to(torch.bfloat16)}
        checkpoint = learner.adapter_checksum(state(policy))
        gathered_keys = [[(chain['rollout_id'], call['episode_segment_index']) for chain in candidate.chain_schedule(plan, rank)
            if chain for call in chain['call_slices']] for rank in range(6)]
        def gather(output, local):
            self.assertEqual(local, sorted(gathered_keys[0])); output[:] = gathered_keys
        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / 'prepared.json'; prepared.write_text(json.dumps(records))
            current = Path(directory) / 'native.json'; current.write_text('{}')
            inputs = {'plan': plan, 'rollouts': rollouts, 'advantages': advantages, 'zero_variance': False,
                'checkpoint_metadata': {'adapter_sha256': checkpoint}, 'prepared_path': prepared,
                'prepared_sha256': learner.old.file_sha256(prepared), 'native_current_path': current,
                'native_current_sha256': learner.old.file_sha256(current)}
            with (patch.object(learner, '_GROUP', {'denominators': denominators, 'interval_count': intervals}),
                patch.object(learner, '_NATIVE_VALUES', native), patch.object(learner, '_ACTIVE_ADMISSION', None),
                patch.object(learner, '_AUDIT_DIRECTORY', None), patch.object(learner, '_ACCUMULATED', set()),
                patch.object(learner, '_ADAPTER_BEFORE', checkpoint), patch.object(learner, '_OPTIMIZER_STEPS', 0),
                patch.object(learner, 'CONTRACT', {**learner.CONTRACT, 'policy_factory': 'qat_bf16_recomputed_policy_v25'}),
                patch.object(learner.old.resum, 'adapter_state', side_effect=state),
                patch.object(learner.old, 'frozen_base_fingerprints', return_value={'CPU_fixture': 'same'}),
                patch.object(learner.old, 'assert_frozen_base'),
                patch.object(learner, 'audit_rollout_parity', return_value={'CPU_fixture_audit_not_runtime': True}) as audit,
                patch.object(candidate, 'require_replicated_head', return_value={'CPU_fixture_topology_not_FSDP': True}),
                patch.object(torch.distributed, 'get_world_size', return_value=6),
                patch.object(torch.distributed, 'get_rank', return_value=0),
                patch.object(torch.distributed, 'all_gather_object', side_effect=gather),
                patch.object(torch.distributed, 'all_reduce') as reduce,
                patch.object(optimizer, 'step', side_effect=AssertionError('Forbidden benchmark step')) as step):
                result = candidate.run(policy, optimizer, inputs, 'cpu', Path(directory) / 'audit', {})
                self.assertEqual(result['optimizer_steps'], 0)
                self.assertEqual((result['training_macro_rounds'], result['training_finite_collectives'],
                    result['training_backwards']), (2, 2, 2))
                self.assertEqual(reduce.call_count, 4)
                self.assertFalse(learner._ACCUMULATED); self.assertIsNone(learner._ADAPTER_BEFORE)
                step.assert_not_called(); audit.assert_called_once()
            for name, value in before_state['state'][0].items():
                torch.testing.assert_close(value, optimizer.state_dict()['state'][0][name], rtol=0, atol=0)
            self.assertEqual(checkpoint, learner.adapter_checksum(state(policy)))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
