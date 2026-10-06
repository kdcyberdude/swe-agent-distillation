"""Full original objective/coverage and held admission/timing checks; CPU only."""
import argparse
import ast
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G / 'adapters'), str(G / 'orchestration'), str(G / 'tests')]
import qat_native_marlin_BASE_full_comparison_v1 as api
import qat_native_marlin_BASE_full_worker_v1 as worker
import launch_qat_native_marlin_BASE_full_parent_v1 as parent
import BASE_cache_resolved_control_gate_v1 as gate
from test_exact_prefix_training_chain_CPU_plan_v2 import fixture
from test_exact_prefix_surrogate_backend_CPU_v1 import CausalToy


class FullBASEChecks(unittest.TestCase):
    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def test_actual_complete144_calls24_rounds_and_full_bounds(self):
        group = G / 'experiments/FRESHHEADK6FASTAPI5BOOT3'
        inputs = api.prepare(group / 'prepared_rollouts.json', group / 'preparation_proof.json',
            group / 'native_current_head_values_v1/native_current_values.json')
        self.assertEqual(inputs['plan']['original_calls'], 144)
        self.assertEqual(worker.learner._GROUP['actions'], 61527)
        self.assertEqual(worker.learner._GROUP['interval_count'], 13)
        self.assertNotIn('cache_selected_keys', inputs); self.assertNotIn('cache_active_segments', inputs)
        keys = []
        for rank in range(6):
            schedule = api.effective_schedule(inputs['rollouts'], inputs['advantages'], rank)
            self.assertEqual(len(schedule), 24); self.assertTrue(all(row[3] for row in schedule))
            keys.extend(worker.learner.call_key(*row[:2]) for row in schedule)
        self.assertEqual(len(keys), len(set(keys))); self.assertEqual(set(keys), set(worker.learner._NATIVE_VALUES))
        bounds = api.storage.workload_bounds(inputs)
        self.assertEqual((bounds['maximum_combined_tokens'], bounds['maximum_action_tokens']), (8767, 2032))
        self.assertTrue(bounds['whole_CPU_cache_shape_eligible'])

    def test_full_two_round_CPU_objective_coverage_and_no_step(self):
        learner = worker.learner
        records, values, denominators, intervals, advantages = fixture()
        # Rank0's two identical toy contexts otherwise cancel with +/-1.
        # Keep a nonzero synthetic objective; every original denominator stays.
        advantages[('synthetic-test', 'attempt-3')] = -0.5
        records = [{**row, 'reward': i % 2, 'reward_source': 'synthetic'} for i, row in enumerate(records)]
        rollouts = [learner.old.resum.Rollout.from_dict(row) for row in records]
        policy = CausalToy(); optimizer = torch.optim.AdamW([policy.adapter], lr=1e-5)
        def state(actual): return {'CPU_fixture_lora_B': actual.adapter.detach().to(torch.bfloat16)}
        checksum = learner.adapter_checksum(state(policy))
        expected = [[learner.call_key(*entry[:2]) for entry in api.effective_schedule(rollouts, advantages, rank)]
            for rank in range(6)]
        def gather(output, local):
            self.assertEqual(local, expected[0]); output[:] = expected
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); prepared = root / 'prepared.json'; prepared.write_text(json.dumps(records))
            current = root / 'native.json'; current.write_text('{}')
            inputs = {'plan': api.planner.plan(records, values, denominators, intervals, advantages),
                'rollouts': rollouts, 'advantages': advantages, 'zero_variance': False, 'group_iteration': 1,
                'initial_BASE_diagnostic': True, 'initial_adapter_sha256': checksum, 'prepared_path': prepared,
                'prepared_sha256': learner.old.file_sha256(prepared), 'native_current_path': current,
                'native_current_sha256': learner.old.file_sha256(current)}
            with (patch.object(learner, '_GROUP', {'denominators': denominators, 'interval_count': intervals}),
                patch.object(learner, '_NATIVE_VALUES', values), patch.object(learner, '_ACCUMULATED', set()),
                patch.object(learner, '_ADAPTER_BEFORE', checksum), patch.object(learner, '_OPTIMIZER_STEPS', 0),
                patch.object(learner, '_ACTIVE_ADMISSION', None), patch.object(learner, '_AUDIT_DIRECTORY', None),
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
                result = api.full_baseline_branch(policy, optimizer, inputs, 'cpu', root / 'audit', {}, 'baseline')
            self.assertEqual(result['training_macro_rounds'], 2)
            self.assertEqual(result['training_backwards'], 2)
            self.assertTrue(result['original_native_objective_loss_exact'])
            self.assertTrue(result['complete_group_backward']); self.assertFalse(result['partial_workload'])
            self.assertEqual(result['selected_original_calls'], 12); self.assertEqual(result['initial_state_updates_completed'], 0)
            self.assertFalse(result['complete_cycle_verified']); self.assertFalse(result['full_K6_speed_qualification'])
            step.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'partial selection forbidden'):
            api.full_baseline_branch(None, None, {'initial_BASE_diagnostic': True, 'group_iteration': 1,
                'cache_selected_keys': []}, 'cpu', root, {}, 'baseline')

    def test_full_admission_cannot_use_old_partial_signal_without_resolved_control(self):
        args = argparse.Namespace(id='RESUMBASECACHEFULLCPU', execute=False,
            first_cycle_receipt=G / 'reports/actual_strict_native_K6_update_export_sync_resume_cycle_v1.json',
            first_cycle_receipt_sha='5aaf608883fd2cebadec3284134eb505bd5fd36bf6f330506c49dc50c18d7ace',
            resolved_control_verdict=None, resolved_control_verdict_sha=None)
        pins = {str(Path(parent.__file__).relative_to(parent.R)): parent.p.sha(Path(parent.__file__))}
        with patch.object(parent, 'source_pins', return_value=pins):
            manifest, receipt = parent.build(args)
            self.assertIsNone(manifest); self.assertFalse(receipt['launch_admitted'])
            self.assertEqual(receipt['timeout_seconds'], 10800); self.assertEqual(receipt['selected_original_calls'], 144)
            args.execute = True
            with self.assertRaisesRegex(RuntimeError, 'resolved-current-boot'): parent.build(args)
            args.execute = False; args.id = 'RESUMBASECACHEPARTIAL2'
            with self.assertRaisesRegex(RuntimeError, 'full BASE namespace'): parent.build(args)
        with (patch.object(worker.controls, 'read_json', return_value={'resolved_control_verdict': {'path': '/CPU/missing'}}),
            patch.object(worker.control_gate, 'verify', side_effect=ValueError('CPU unresolved negative')),
            patch.object(worker, '_original_full_preflight') as original):
            with self.assertRaisesRegex(ValueError, 'unresolved'): worker.preflight(Path('/CPU/manifest.json'))
            original.assert_not_called()

    def test_full_common_flags_restore_and_both_branches_refuse_asymmetric_setting(self):
        prior = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
        def interrupted(path):
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
            raise RuntimeError('CPU full interrupted')
        with (patch.object(worker.controls, 'read_json', return_value={'control_deterministic_algorithms': True}),
            patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}),
            patch.object(worker, '_full_run', side_effect=interrupted)):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'): worker.run(Path('/CPU/full.json'))
        self.assertEqual((torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled()), prior)
        with patch.object(api, '_profiled') as body:
            for branch in ('baseline', 'whole_cpu_cache'):
                with self.assertRaisesRegex(ValueError, 'COMMON backend'):
                    api.run_branch(None, None, {'control_deterministic_algorithms': not prior[0]}, 'cpu', None, {}, branch)
            body.assert_not_called()

    def test_timing_includes_gradient_IO_and_one_shared_initialization_without_cycle_claim(self):
        for name in ('owned_start', '_full_run', 'load_initial_BASE', 'reset_branch', '_original_full_preflight'):
            self.assertIs(getattr(worker, name).__globals__, worker.__dict__)
        loop = next(node for node in ast.walk(worker._run_tree) if isinstance(node, ast.For)
            and ast.unparse(node.target) == 'branch')
        body = ast.unparse(loop)
        self.assertLess(body.index('whole_branch_started ='), body.index('reset_branch('))
        self.assertLess(body.index('save_gradients('), body.index("whole_branch_wall_seconds_including_gradient_IO"))
        self.assertLess(body.index('atomic_new_json('), body.index("whole_branch_wall_seconds_including_gradient_IO"))
        text = ast.unparse(worker._run_tree)
        self.assertEqual(text.count('load_initial_BASE('), 1); self.assertNotIn('optimizer.step(', text)
        self.assertIn("'initial_model_loads': 1", text); self.assertIn("'checkpoint_loads': 0", text)
        self.assertIn('charged = wall + (loaded - started)', text)
        self.assertIn("'full_K6_speed_qualification': False", text)
        self.assertIn("'end_to_end_half_elapsed_verified': False", text)

    def test_gate_refuses_old_useful_partial_and_stale_boot_and_preserves_raw_negative(self):
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        row = {'kind': 'ROOT_BASE_cache_resolved_control_verdict_v1', 'status': 'pass', 'current_boot_id': boot,
            'root_control_resolved_for_full_zero_step_diagnostic': True, 'resolution': 'CPU fixture only',
            'production_admission': False, 'comparison_tolerance': None}
        for wrong in ({'kind': 'actual_BASE_partial_cache_comparison_v1'}, {'current_boot_id': 'CPU-old-boot'},
            {'root_control_resolved_for_full_zero_step_diagnostic': False}, {'comparison_tolerance': 0.02}):
            with patch.object(gate.proof, 'checked', return_value={**row, **wrong}):
                with self.assertRaisesRegex(ValueError, 'resolved control verdict'):
                    gate.verify({'path': str(G / 'reports/CPU_fixture_control.json'), 'sha256': '0'*64})
        negative = worker.controls.read_json(G / 'experiments/RESUMBASECACHEPARTIAL1/rank_0_result.json')
        fixture_result = {'branches': {'baseline0': negative['branches']['baseline'],
            'baseline1': negative['branches']['baseline'], 'whole_cpu_cache': negative['branches']['whole_cpu_cache']},
            'gradient_comparisons': {name: negative['gradient_comparison'] for name in gate.PAIRS}}
        outcome = gate.raw_outcome(fixture_result)
        self.assertTrue(outcome['all240_prepared_buffers_exact'])
        self.assertFalse(outcome['gradient_comparisons']['baseline0_vs_cache']['all_six_ranks_exact_equal'])
        self.assertEqual(outcome['gradient_comparisons']['baseline0_vs_cache']['global_relative_l2_difference'],
            0.020180847741498885)


if __name__ == '__main__': unittest.main(verbosity=2)
