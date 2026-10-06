"""Effective V4 binding, original loss math and bounded zero-step comparison."""
import contextlib
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G / 'adapters'), str(G / 'orchestration'), str(G / 'tests')]
import exact_prefix_factory25_same_state_comparison_v1 as api
import exact_prefix_factory25_same_state_worker_v1 as worker
import launch_exact_prefix_factory25_same_state_parent_v1 as parent
import resum_grpo_training_native_value_v4 as learner
from test_exact_prefix_training_chain_CPU_plan_v2 import fixture
from test_exact_prefix_surrogate_backend_CPU_v1 import CausalToy


class SameStateChecks(unittest.TestCase):
    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_effective_update_schedule_binding_144_calls_24_rounds_and_tail(self):
        segment = learner.old.resum.Segment((1, 2), (False, True), (None, 0.), 0)
        rollouts = [NS(task_id='CPU', rollout_id=str(index), segments=[copy.deepcopy(segment) for _ in range(24)])
            for index in range(6)]
        advantages = {('CPU', str(index)): (-1.) ** index for index in range(6)}
        schedule_function = learner._update.__globals__['serialized_segment_schedule']
        self.assertIs(schedule_function, learner.serialized_segment_schedule)
        self.assertEqual(schedule_function.__name__, 'parallel_segment_schedule')
        self.assertTrue(schedule_function.__code__.co_filename.endswith('qat_recomputed_serial_update_v11.py'))
        schedules = [api.effective_schedule(rollouts, advantages, rank) for rank in range(6)]
        self.assertEqual([len(schedule) for schedule in schedules], [24] * 6)
        self.assertTrue(all(real for schedule in schedules for _, _, _, real in schedule))
        keys = [learner.call_key(rollout, call) for schedule in schedules for rollout, call, _, real in schedule if real]
        self.assertEqual(len(set(keys)), 144)
        rollouts[-1].segments.pop()
        schedules = [api.effective_schedule(rollouts, advantages, rank) for rank in range(6)]
        self.assertEqual([len(schedule) for schedule in schedules], [24] * 6)
        self.assertEqual(sum(not real for schedule in schedules for _, _, _, real in schedule), 1)
        self.assertIsNone(learner.call_key(*schedules[-1][-1][:2]))

    def test_exact_original_native_loss_terms_follow_effective_schedule_and_prefix_sum(self):
        records, native, denominators, intervals, advantages = fixture()
        rollouts = [learner.old.resum.Rollout.from_dict({**record, 'reward': 0., 'reward_source': 'synthetic'})
            for record in records]
        plan = api.planner.plan(records, native, denominators, intervals, advantages)
        inputs = {'plan': plan, 'rollouts': rollouts, 'advantages': advantages}
        with patch.object(learner, '_NATIVE_VALUES', native):
            for rank in range(6):
                expected = api.expected_losses(inputs, rank, 'baseline', 'cpu')
                actual = []
                for rollout, segment, advantage, real in api.effective_schedule(rollouts, advantages, rank):
                    self.assertTrue(real)
                    key = learner.call_key(rollout, segment)
                    current = torch.tensor(native[key], dtype=torch.float32)
                    old = torch.tensor([value for value, active in zip(segment.old_logprobs, segment.action_mask)
                        if active], dtype=torch.float32)
                    actual.append((learner.old.resum.clipped_grpo_loss(current, old, advantage, clip_epsilon=.2)
                        / (denominators[(rollout.task_id, rollout.rollout_id, segment.resum_segment_index)] * intervals)).item())
                self.assertEqual(expected, actual)
                self.assertEqual(len(expected), 2)
                prefix_losses = api.expected_losses(inputs, rank, 'prefix', 'cpu')
                self.assertEqual(len(prefix_losses), 1)
            with self.assertRaisesRegex(ValueError, 'two prespecified'):
                api.expected_losses(inputs, 0, 'retry', 'cpu')
        def loss64(current, old, advantage, denominator):
            ratio = (torch.tensor(current, dtype=torch.float64)
                - torch.tensor(old, dtype=torch.float64)).clamp(-20, 20).exp()
            return -torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage).sum() / denominator
        original64 = [loss64(native[(record['rollout_id'], index)],
            [value for value, active in zip(segment['old_logprobs'], segment['action_mask']) if active],
            advantages[(record['task_id'], record['rollout_id'])],
            denominators[(record['task_id'], record['rollout_id'], segment['resum_segment_index'])] * intervals)
            for record in records for index, segment in enumerate(record['segments'])]
        planned64 = [loss64(call['current_native_logprobs'], call['old_logprobs'], call['advantage'],
            call['compaction_action_count'] * call['compaction_count'])
            for chain in plan['chains'] for call in chain['call_slices']]
        self.assertTrue(torch.equal(torch.stack(original64), torch.stack(planned64)))
        self.assertTrue(torch.equal(torch.stack(original64).sum(), torch.stack(planned64).sum()))

    def test_exact_fp64_toy_gradients_through_original_V4_and_prefix_backwards(self):
        records, native, denominators, intervals, advantages = fixture()
        advantages = {key: (1. if index % 2 == 0 else -.5) for index, key in enumerate(advantages)}
        for record in records:
            for index, segment in enumerate(record['segments']):
                segment['old_logprobs'] = [0. if active else None for active in segment['action_mask']]
                native[(record['rollout_id'], index)] = [0.] * sum(segment['action_mask'])
        rollouts = [learner.old.resum.Rollout.from_dict({**record, 'reward': 0., 'reward_source': 'synthetic'})
            for record in records]
        plan = api.planner.plan(records, native, denominators, intervals, advantages)
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.adapter = torch.nn.Parameter(torch.tensor(.5, dtype=torch.float64))
                self.lm_head = torch.nn.Identity()
                self.config = NS(final_logit_softcapping=None)
            def forward(self, ids):
                return (ids.to(torch.float64) * self.adapter).unsqueeze(-1)
        def selected(hidden, head, ids, positions, **kwargs):
            return hidden[positions - 1, 0].float()
        totals = {branch: torch.zeros((), dtype=torch.float64) for branch in ('baseline', 'prefix')}
        coverage = {branch: [] for branch in totals}
        padding = (rollouts[0], learner.old.resum.Segment(rollouts[0].segments[0].input_ids[:2],
            (False, True), (None, 0.), 0))
        with (patch.object(learner, '_GROUP', {'denominators': denominators, 'interval_count': intervals}),
            patch.object(learner, '_NATIVE_VALUES', native),
            patch.object(learner.old.resum, 'selected_logprobs', side_effect=selected),
            patch.object(learner.old.resum, '_train_collective_finite_loss'),
            patch.object(torch.distributed, 'get_world_size', return_value=6)):
            for branch in totals:
                for rank in range(6):
                    policy = Toy()
                    with patch.object(learner, '_ACCUMULATED', set()):
                        if branch == 'baseline':
                            for rollout, segment, advantage, real in api.effective_schedule(rollouts, advantages, rank):
                                learner.backward_segment(policy, rollout, segment, advantage, 'cpu')
                            coverage[branch].extend(learner._ACCUMULATED)
                        else:
                            for chain in api.prefix.chain_schedule(plan, rank):
                                _, keys = api.prefix.backward_round(policy, chain, padding, 'cpu')
                                coverage[branch].extend(keys)
                    totals[branch] += policy.adapter.grad
        self.assertTrue(torch.equal(totals['baseline'], totals['prefix']))
        self.assertTrue(torch.equal(totals['baseline'] / 6, totals['prefix'] / 6))
        self.assertNotEqual(totals['baseline'].item(), 0.)
        for keys in coverage.values():
            self.assertEqual(len(keys), len(native))
            self.assertEqual(set(keys), set(native))

    def test_actual_bf16_AdamW_one_load_two_branches_reset_and_saved_difference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            policy = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
            optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-5)
            policy(torch.ones(1, 2, dtype=torch.bfloat16)).square().sum().backward()
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
            saved_state = worker.state_summary(optimizer.state_dict())
            manifest_path = root / 'manifest.json'; manifest_path.write_text('{}')
            manifest = {'source_sha256': {}}
            observed = []
            cpu_rng = torch.get_rng_state().clone()
            def branch_run(policy, optimizer, inputs, device, audit, pins, branch):
                self.assertTrue(all(parameter.grad is None for parameter in policy.parameters()))
                self.assertTrue(torch.equal(cpu_rng, torch.get_rng_state()))
                with self.assertRaisesRegex(RuntimeError, 'steps are forbidden'): optimizer.step()
                policy(torch.ones(1, 2, dtype=torch.bfloat16)).square().sum().backward()
                if branch == 'prefix': policy.weight.grad.flatten()[0] += 1.
                observed.append(branch)
                return {'rank': 0, 'grad_norm': float(policy.weight.grad.double().norm()),
                    'optimizer_steps': 0, 'backward_seconds': 2. if branch == 'baseline' else .5}
            with (patch.object(worker, 'owned_start', return_value=(manifest, {}, {}, root, 0, {'CPU_fixture': True})),
                patch.object(worker, 'immutable_inputs', return_value={'CPU_fixture_file': 'unchanged'}),
                patch.object(worker, 'load_checkpoint1', return_value=(policy, optimizer, torch.device('cpu'), saved_state)) as load,
                patch.object(worker.benchmark, 'factory25_scope', side_effect=contextlib.nullcontext),
                patch.object(worker.benchmark, 'run_branch', side_effect=branch_run),
                patch.object(torch.cuda, 'get_rng_state', side_effect=lambda _: torch.get_rng_state()),
                patch.object(torch.cuda, 'set_rng_state', side_effect=lambda state, _: torch.set_rng_state(state)),
                patch.object(torch.cuda, 'synchronize'), patch.object(torch.cuda, 'reset_peak_memory_stats'),
                patch.object(torch.cuda, 'max_memory_allocated', return_value=0),
                patch.object(torch.cuda, 'max_memory_reserved', return_value=0),
                patch.object(torch.distributed, 'barrier'), patch.object(torch.distributed, 'all_reduce'),
                patch.object(torch.distributed, 'destroy_process_group'),
                patch.dict(os.environ, {'INVOCATION_ID': 'CPU-fixture-no-service'})):
                worker.run(manifest_path)
            load.assert_called_once()
            self.assertEqual(observed, ['baseline', 'prefix'])
            self.assertEqual(worker.state_summary(optimizer.state_dict()), saved_state)
            self.assertIsNone(policy.weight.grad)
            result = json.loads((root / 'rank_0_result.json').read_text())
            self.assertEqual(result['checkpoint_loads'], 1)
            self.assertEqual(result['optimizer_steps'], 0)
            self.assertFalse(result['gradient_comparison']['all_six_ranks_exact_equal'])
            self.assertGreater(result['gradient_comparison']['global_max_abs_difference'], 0)
            self.assertIsNone(result['gradient_comparison']['comparison_tolerance'])
            self.assertTrue(result['backward_half_elapsed_observed'])
            self.assertFalse(result['end_to_end_half_elapsed_verified'])
            self.assertFalse(result['BF16_gradient_geometry_qualified'])
            for branch in ('baseline', 'prefix'):
                tensors = load_file(str(root / branch / 'gradients-rank0.safetensors'))
                self.assertEqual(set(tensors), {'weight.local_fp32', 'weight.local_bf16'})
                torch.testing.assert_close(tensors['weight.local_fp32'], tensors['weight.local_bf16'].float(), rtol=0, atol=0)

    def test_generated_baseline_API_runs_effective_original_backward_no_step(self):
        records, native, denominators, intervals, advantages = fixture()
        advantages = {key: (1. if index % 2 == 0 else -.5) for index, key in enumerate(advantages)}
        records = [{**record, 'reward': index % 2, 'reward_source': 'synthetic'}
            for index, record in enumerate(records)]
        rollouts = [learner.old.resum.Rollout.from_dict(record) for record in records]
        plan = api.planner.plan(records, native, denominators, intervals, advantages)
        policy = CausalToy()
        optimizer = torch.optim.AdamW([policy.adapter], lr=1e-5)
        optimizer.state[policy.adapter] = {'step': torch.tensor(1.),
            'exp_avg': torch.zeros_like(policy.adapter), 'exp_avg_sq': torch.ones_like(policy.adapter)}
        before_state = worker.state_summary(optimizer.state_dict())
        def state(actual): return {'CPU_fixture_lora_B': actual.adapter.detach().to(torch.bfloat16)}
        checkpoint = learner.adapter_checksum(state(policy))
        gathered = [[learner.call_key(rollout, segment) for rollout, segment, _, real
            in api.effective_schedule(rollouts, advantages, rank) if real] for rank in range(6)]
        def gather(output, local):
            self.assertEqual(local, sorted(gathered[0]))
            output[:] = gathered
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = root / 'prepared.json'; prepared.write_text(json.dumps(records))
            current = root / 'native.json'; current.write_text('{}')
            inputs = {'plan': plan, 'rollouts': rollouts, 'advantages': advantages, 'zero_variance': False,
                'group_iteration': 4, 'checkpoint_metadata': {'adapter_sha256': checkpoint},
                'prepared_path': prepared, 'prepared_sha256': learner.old.file_sha256(prepared),
                'native_current_path': current, 'native_current_sha256': learner.old.file_sha256(current)}
            with (patch.object(learner, '_GROUP', {'denominators': denominators, 'interval_count': intervals}),
                patch.object(learner, '_NATIVE_VALUES', native), patch.object(learner, '_ACTIVE_ADMISSION', None),
                patch.object(learner, '_AUDIT_DIRECTORY', None), patch.object(learner, '_ACCUMULATED', set()),
                patch.object(learner, '_ADAPTER_BEFORE', checkpoint), patch.object(learner, '_OPTIMIZER_STEPS', 0),
                patch.object(learner, 'CONTRACT', {**learner.CONTRACT, 'policy_factory': 'qat_bf16_recomputed_policy_v25'}),
                patch.object(learner.old.resum, 'adapter_state', side_effect=state),
                patch.object(learner.old, 'frozen_base_fingerprints', return_value={'CPU_fixture': 'same'}),
                patch.object(learner.old, 'assert_frozen_base'),
                patch.object(learner, 'audit_rollout_parity', return_value={'CPU_fixture_not_native': True}),
                patch.object(api, 'require_replicated_head', return_value={'CPU_fixture_not_FSDP': True}),
                patch.object(torch.distributed, 'get_world_size', return_value=6),
                patch.object(torch.distributed, 'get_rank', return_value=0),
                patch.object(torch.distributed, 'all_gather_object', side_effect=gather),
                patch.object(torch.distributed, 'all_reduce'),
                patch.object(optimizer, 'step', side_effect=AssertionError('Forbidden')) as step):
                result = api.run_branch(policy, optimizer, inputs, 'cpu', root / 'audit', {}, 'baseline')
                self.assertEqual(result['training_macro_rounds'], 2)
                self.assertEqual(result['real_call_forwards'], 2)
                self.assertEqual(result['group_iteration'], 4)
                self.assertTrue(result['original_native_objective_loss_exact'])
                self.assertEqual(result['effective_baseline_schedule']['name'], 'parallel_segment_schedule')
                self.assertFalse(learner._ACCUMULATED)
                self.assertIsNone(learner._ADAPTER_BEFORE)
                step.assert_not_called()
            self.assertEqual(worker.state_summary(optimizer.state_dict()), before_state)

    def test_final_namespace_bounded_preflight_and_dry_parent_no_launch(self):
        for name in ('owned_start', 'load_checkpoint1', '_original_preflight', 'save_gradients'):
            self.assertIs(getattr(worker, name).__globals__, worker.__dict__)
        for name in ('build', 'main', 'execute'):
            self.assertIs(getattr(parent, name).__globals__, parent.__dict__)
        manifest = {'comparison_branches': ['baseline', 'prefix'], 'checkpoint_loads': 1,
            'gradient_comparison': 'named_unclipped_gradients_no_new_tolerance'}
        with patch.object(worker, '_prefix_preflight', return_value=(manifest, {}, {})):
            self.assertIs(worker.preflight(Path('/CPU/unused'))[0], manifest)
            manifest['comparison_branches'].append('repeat')
            with self.assertRaisesRegex(ValueError, 'bounded'): worker.preflight(Path('/CPU/unused'))
        args = NS(id='RESUMEXACTPREFIXCOMPARECPU', execute=False, update=None, rollouts=None,
            provenance=None, native_current_values=None, model_receipt=None, model_receipt_sha=None)
        with patch.object(parent.c, 'live_preflight', side_effect=AssertionError('Runtime resource action')):
            built, ready = parent.build(args)
            self.assertIsNone(built)
            self.assertFalse(ready['launch_admitted'])
            self.assertEqual(ready['optimizer_steps'], 0)


if __name__ == '__main__':
    unittest.main()
