"""Focused isolated full-group step, ownership, diagnostic state and timer checks."""
import argparse
import ast
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G / 'adapters'), str(G / 'orchestration'), str(G / 'tests')]
import BASE_cache_matched_cycle_common_v1 as common
import BASE_cache_matched_cycle_comparison_v1 as api
import BASE_cache_matched_cycle_update_worker_v1 as update
import BASE_cache_matched_cycle_restore_worker_v1 as restore
import launch_BASE_cache_matched_cycle_parent_v1 as parent
from test_exact_prefix_training_chain_CPU_plan_v2 import fixture
from test_exact_prefix_surrogate_backend_CPU_v1 import CausalToy


class MatchedCycleChecks(unittest.TestCase):
    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def test_actual_complete_original144_and_guard_cleanup_only_delta(self):
        group = G / 'experiments/FRESHHEADK6FASTAPI5BOOT3'
        inputs = api.prepare(group / 'prepared_rollouts.json', group / 'preparation_proof.json',
            group / 'native_current_head_values_v1/native_current_values.json')
        self.assertEqual(inputs['plan']['original_calls'], 144)
        self.assertEqual((common.learner._GROUP['actions'], common.learner._GROUP['interval_count']), (61527, 13))
        keys = []
        for rank in range(6):
            schedule = api.full.effective_schedule(inputs['rollouts'], inputs['advantages'], rank)
            self.assertEqual(len(schedule), 24); self.assertTrue(all(row[3] for row in schedule))
            keys += [common.learner.call_key(*row[:2]) for row in schedule]
        self.assertEqual(len(set(keys)), 144); self.assertEqual(set(keys), set(common.learner._NATIVE_VALUES))
        original = copy.deepcopy(api.full._tree)
        original.body[0].name = '_guarded_full_backward'
        original.body[0].body = [node for node in original.body[0].body
            if not (isinstance(node, ast.Assign) and ast.unparse(node) in api._removed
                and original.body[0].body.index(node) > next(i for i, row in enumerate(original.body[0].body) if isinstance(row, ast.For)))]
        self.assertEqual(ast.dump(api._tree, include_attributes=False), ast.dump(original, include_attributes=False))
        self.assertEqual(api._removed, ['learner._ACCUMULATED = set()', 'learner._ADAPTER_BEFORE = None'])

    def test_actual_CPU_backward_coverage_arms_original_guard_one_step(self):
        learner = common.learner
        records, values, denominators, intervals, advantages = fixture()
        advantages[('synthetic-test', 'attempt-3')] = -.5
        records = [{**row, 'reward': i % 2, 'reward_source': 'synthetic'} for i, row in enumerate(records)]
        rollouts = [learner.old.resum.Rollout.from_dict(row) for row in records]
        policy = CausalToy(); optimizer = torch.optim.AdamW([policy.adapter], lr=1e-5)
        def state(actual): return {'CPU_fixture_lora_B': actual.adapter.detach().to(torch.bfloat16)}
        checksum = learner.adapter_checksum(state(policy))
        expected = [[learner.call_key(*entry[:2]) for entry in api.full.effective_schedule(rollouts, advantages, rank)] for rank in range(6)]
        def gather(output, local): self.assertEqual(local, expected[0]); output[:] = expected
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); prepared = root / 'prepared.json'; prepared.write_text(json.dumps(records))
            current = root / 'native.json'; current.write_text('{}')
            inputs = {'plan': api.full.planner.plan(records, values, denominators, intervals, advantages),
                'rollouts': rollouts, 'advantages': advantages, 'zero_variance': False, 'group_iteration': 1,
                'initial_BASE_diagnostic': True, 'initial_adapter_sha256': checksum, 'prepared_path': prepared,
                'prepared_sha256': learner.old.file_sha256(prepared), 'native_current_path': current,
                'native_current_sha256': learner.old.file_sha256(current)}
            with (patch.object(learner, '_GROUP', {'denominators': denominators, 'interval_count': intervals}),
                patch.object(learner, '_NATIVE_VALUES', values), patch.object(learner, '_ACCUMULATED', set()),
                patch.object(learner, '_ADAPTER_BEFORE', checksum), patch.object(learner, '_OPTIMIZER_STEPS', 0),
                patch.object(learner, '_ACTIVE_ADMISSION', None), patch.object(learner, '_AUDIT_DIRECTORY', None),
                patch.object(learner.old.resum, 'adapter_state', side_effect=state),
                patch.object(learner.old, 'frozen_base_fingerprints', return_value={'CPU_fixture': 'same'}),
                patch.object(learner.old, 'assert_frozen_base'),
                patch.object(learner, 'audit_rollout_parity', return_value={'CPU_fixture_not_native': True}),
                patch.dict(api._guarded_full_backward.__globals__, {'require_replicated_head': lambda policy: {'CPU_fixture_not_FSDP': True}}),
                patch.object(torch.distributed, 'get_world_size', return_value=6), patch.object(torch.distributed, 'get_rank', return_value=0),
                patch.object(torch.distributed, 'all_gather_object', side_effect=gather), patch.object(torch.distributed, 'all_reduce')):
                result = api._full_baseline(policy, optimizer, inputs, 'cpu', root / 'audit', {}, 'baseline')
                self.assertEqual(sorted(learner._ACCUMULATED), expected[0]); self.assertEqual(learner._ADAPTER_BEFORE, checksum)
                before = policy.adapter.detach().clone()
                update.clip_and_step(policy, optimizer, result['grad_norm'])
                self.assertEqual(learner._OPTIMIZER_STEPS, 1); self.assertFalse(torch.equal(before, policy.adapter))
                self.assertEqual(set(common.state_summary(optimizer.state_dict())['optimizer_step_values']), {1.})
                with self.assertRaisesRegex(RuntimeError, 'Exactly one complete-group'): update.clip_and_step(policy, optimizer, result['grad_norm'])

    def test_candidate_negative_saved_before_step_and_no_new_tolerance(self):
        negative = {'all_six_ranks_exact_equal': False, 'global_unequal_elements': 1, 'global_max_abs_difference': .125,
            'global_relative_l2_difference': .25, 'comparison_tolerance': None}
        result = {'losses': [1.], 'grad_norm': 2., 'all240_packed_buffers_match_baseline': True,
            'all_original_call_selected_forward_outputs_exact_equal': True}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); baseline = {'diagnostic_gradients': {'path': str(root / 'old'), 'sha256': 'CPU'},
                'backward': {'losses': [1.], 'grad_norm': 2.}}
            with (patch.object(update, 'phase_record', return_value=baseline), patch.object(update.controls, 'digest', return_value='CPU'),
                patch.object(update, 'compare_gradients', return_value=negative), patch.object(torch.distributed, 'all_reduce'),
                patch.object(update.learner, '_OPTIMIZER_STEPS', 0), patch.object(update.learner, 'guarded_optimizer_step') as step):
                with self.assertRaisesRegex(ValueError, 'optimizer step is refused'):
                    update.compare_before_step(root / 'manifest', {}, 'whole_cpu_cache', 0, result, {}, 'cpu', root)
            raw = json.loads((root / 'comparison-before-step-rank0.json').read_text())
            self.assertFalse(raw['all_six_ranks_exact_equal']); self.assertIsNone(raw['comparison_tolerance'])
            self.assertEqual(raw['candidate_optimizer_steps_at_comparison'], 0); step.assert_not_called()

    def test_metadata_and_original_reader_refusal_cache_release_bindings(self):
        manifest = {'resource_request': {'artifact_root': '/CPU_fixture'}, 'source_sha256': {'CPU': 'x'},
            'benchmark_prepared_rollouts': '/CPU_prepared'}
        with patch.object(common.controls, 'digest', return_value='a' * 64), patch.dict(os.environ, {'INVOCATION_ID': 'CPU'}):
            metadata = common.diagnostic_metadata(manifest, 'whole_cpu_cache', 'b' * 64, 'c' * 64,
                [{'optimizer': 'd' * 64, 'rng': 'e' * 64}] * 6)
        self.assertFalse({'updates_completed', 'applied_prepared_sha256', 'policy_version', 'contract'}.intersection(metadata))
        self.assertEqual(metadata['diagnostic_runtime_profile']['candidate_CPU_limit_bytes'], 16535715840)
        self.assertEqual(metadata['unchanged_math_source_contract'], common.learner.CONTRACT)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root / 'training_state.json').write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'Resume identity'):
                common.learner.verify_resume(root, 'diag', 'b'*64, common.controls.CHECKPOINT_SHA, 'z'*64)
        self.assertTrue(common.require_cache_closed()['whole_CPU_cache_scope_closed'])
        with patch.object(api.storage.native, '_current_layer', lambda *args: None):
            with self.assertRaisesRegex(ValueError, 'released before'): common.require_cache_closed()

    def test_common_flags_before_CUDA_and_restore_on_failure(self):
        prior = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
        with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}):
            with self.assertRaisesRegex(RuntimeError, 'CPU interrupted'):
                with common.common_backend():
                    self.assertTrue(torch.are_deterministic_algorithms_enabled())
                    self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled()); raise RuntimeError('CPU interrupted')
        self.assertEqual((torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()), prior)
        with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':16:8'}):
            with self.assertRaisesRegex(ValueError, 'precede CUDA'): 
                with common.common_backend(): pass
        with patch.object(torch.cuda, 'is_initialized', return_value=True), patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}):
            with self.assertRaisesRegex(ValueError, 'precede CUDA'):
                with common.common_backend(): pass

    def test_coordinator_owner_changes_only_MainPID_argv_not_resource_lease_checks(self):
        tree = ast.parse(__import__('inspect').getsource(common.ownership.original_owner_gate))
        tree.body[0].name = 'coordinator_owner_gate'
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'entry':
                node.value = ast.parse("command.index('/usr/bin/python3')", mode='eval').body
            elif isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'allowed':
                node.value = ast.parse('[command[entry:]]', mode='eval').body
        self.assertEqual(ast.dump(tree, include_attributes=False), ast.dump(common._owner_tree, include_attributes=False))
        header = ast.unparse(common._header)
        self.assertIn('coordinator_owner_gate(manifest, owner)', header)
        self.assertLess(header.index('coordinator_owner_gate('), header.index('torch.cuda.set_device('))
        self.assertIn('require_lease(learner.BASE)', header)
        with self.assertRaisesRegex(ValueError, 'coordinator MainPID argv'):
            common.coordinator_owner_gate({'command': ['/usr/bin/python3', '/CPU_bad'], 'coordinator_command': ['/CPU_wrong']}, {})

    def test_timer_boundary_fresh_groups_original_storage_scope_and_no_registry_calls(self):
        tree = ast.parse(Path(parent.__file__).read_text()); text = ast.unparse(tree)
        loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For) and ast.unparse(node.target) == 'arm')
        body = ast.unparse(loop)
        self.assertLess(body.index('arm_start ='), body.index('subprocess.run('))
        self.assertLess(body.index("'arm_completion_untimed.json'"), body.index('arm_end ='))
        self.assertLess(body.index('arm_end ='), body.index("'arm_elapsed.json'"))
        self.assertIn('29804', body); self.assertIn('29805', body)
        self.assertIn('require_phase_rows(', body); self.assertIn('global_deadline', body)
        self.assertNotIn('optimizer.step(', text); self.assertNotIn('REGISTRY', text)
        update_text = Path(update.__file__).read_text()
        self.assertLess(update_text.index('closed = require_cache_closed()'), update_text.index('scale = clip_and_step('))
        self.assertLess(update_text.index('comparison = compare_before_step('), update_text.index('scale = clip_and_step('))
        self.assertNotIn('optimizer.step(', update_text)
        self.assertIn('learner.restore_resume(policy, optimizer, update, rank, device)', Path(restore.__file__).read_text())
        self.assertIs(common.learner.guarded_optimizer_step.__globals__, common.learner.__dict__)

    def test_actual_control_CPU_dry_and_held_execute_stop_before_resource_actions(self):
        args = argparse.Namespace(id='RESUMBASECYCLECPUCHECK', execute=False, parent_packet_sha=None,
            source_review=None, source_review_sha=None,
            first_cycle_receipt=G / 'reports/actual_strict_native_K6_update_export_sync_resume_cycle_v1.json',
            first_cycle_receipt_sha='5aaf608883fd2cebadec3284134eb505bd5fd36bf6f330506c49dc50c18d7ace',
            resolved_control_verdict=G / 'reports/root_actual_COMMON_cache_control_resolution_v1.json',
            resolved_control_verdict_sha='ae1e9435c96e11cfde385e4847007429b411bb50439abbddf5a245ca5928935c')
        manifest, ready = parent.build(args)
        self.assertFalse(ready['CUDA_initialized']); self.assertFalse(ready['launch_admitted'])
        self.assertEqual(manifest['coordinator_command'][0], '/usr/bin/python3')
        self.assertEqual(manifest['diagnostic_runtime_profile'], common.PROFILE)
        self.assertFalse((G / 'experiments' / args.id).exists())
        with patch.object(parent.c, 'live_preflight') as live, patch.object(parent.c, 'launch_owned') as launch:
            with self.assertRaisesRegex(RuntimeError, 'Independent source review required'): parent.execute(manifest, ready)
            live.assert_not_called(); launch.assert_not_called()
        args.resolved_control_verdict = None; args.execute = True
        with self.assertRaisesRegex(RuntimeError, 'current-boot strict control'): parent.build(args)
        args.execute = False; args.id = 'RESUMBASECACHEFULLCPU'
        with self.assertRaisesRegex(RuntimeError, 'matched-cycle namespace'): parent.build(args)


if __name__ == '__main__': unittest.main(verbosity=2)
