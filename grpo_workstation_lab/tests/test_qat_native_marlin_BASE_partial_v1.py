"""Focused BASE diagnostic admission and original objective checks, CPU only."""
import argparse
import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G / 'adapters'), str(G / 'orchestration'), str(G / 'tests')]
import qat_native_marlin_BASE_partial_comparison_v1 as base
import qat_native_marlin_BASE_partial_worker_v1 as worker
import launch_qat_native_marlin_BASE_partial_parent_v1 as parent
from test_exact_prefix_training_chain_CPU_plan_v2 import fixture
from test_exact_prefix_surrogate_backend_CPU_v1 import CausalToy


class BASEPartialChecks(unittest.TestCase):
    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_complete_group_full_native_proof_and_original_selected_calls(self):
        group = G / 'experiments/FRESHHEADK6FASTAPI5BOOT3'
        inputs = base.prepare(group / 'prepared_rollouts.json', group / 'preparation_proof.json',
            group / 'native_current_head_values_v1/native_current_values.json')
        self.assertEqual(inputs['plan']['original_calls'], 144)
        self.assertEqual(worker.learner._GROUP['actions'], 61527)
        self.assertEqual(worker.learner._GROUP['interval_count'], 13)
        self.assertEqual(len(worker.learner._NATIVE_VALUES), 144)
        self.assertEqual([r.reward for r in inputs['rollouts']], [1., 1., 0., 1., 0., 0.])
        self.assertTrue(all(r.policy_version == 'base' for r in inputs['rollouts']))
        self.assertEqual(inputs['group_iteration'], 1)
        self.assertEqual(len(inputs['cache_selected_keys']), 6)
        for rank in range(6):
            original = base.partial.baseline.effective_schedule(inputs['rollouts'], inputs['advantages'], rank)
            self.assertEqual(base.selected_schedule(inputs['rollouts'], inputs['advantages'], rank),
                [next(entry for entry in original if entry[3])])
        self.assertEqual(base.storage.workload_bounds(inputs)['maximum_combined_tokens'], 4907)
        self.assertEqual(base.storage.workload_bounds(inputs)['maximum_action_tokens'], 302)
        self.assertNotIn('checkpoint_metadata', inputs)
        self.assertNotIn('checkpoint', inputs)

    def test_first_cycle_and_zero_step_namespace_are_mandatory_before_load(self):
        artifact = G / 'experiments/RESUMBASECACHECPUTEST'
        group = G / 'experiments/FRESHHEADK6FASTAPI5BOOT3'
        manifest = {'id': artifact.name, 'kind': 'qat_native_marlin_BASE_partial_parent_v1',
            'unit': 'grpo-lab-resumbasecachecputest.service', 'root_restore_evaluation_authorized': True,
            'optimizer_steps': 0, 'optimizer_admission': False, 'production_admission': False, 'exports': 0,
            'candidate_checkpoint_consumption': False, 'input_consumption': False, 'partial_workload': True,
            'selected_original_calls': 6, 'selection': 'first_real_original_call_per_rank',
            'benchmark_mode': 'historical_initial_BASE_group1_partial_zero_step',
            'comparison_branches': ['baseline', 'whole_cpu_cache'], 'checkpoint_loads': 0,
            'initial_model_loads': 1, 'gradient_comparison': 'named_unclipped_gradients_no_new_tolerance',
            'comparison_tolerance': None, 'cache_storage_diagnostic': True, 'source_sha256': {},
            'first_cycle_receipt': {'path': '/CPU/not-an-actual-cycle', 'sha256': 'a'*64},
            'current_model_identity': {'path': '/CPU/not-a-model-proof', 'sha256': 'b'*64},
            'resource_request': {'artifact_root': str(artifact), 'host_ram_peak_gib_estimate': 160,
                'host_ram_reserve_gib': 32, 'timeout_seconds': 1800},
            'benchmark_prepared_rollouts': str(group / 'prepared_rollouts.json'),
            'benchmark_provenance': str(group / 'preparation_proof.json'),
            'benchmark_native_current_values': str(group / 'native_current_head_values_v1/native_current_values.json')}
        with (patch.object(worker.controls, 'read_json', return_value=manifest),
            patch.object(worker.controls, 'pinned', side_effect=lambda path, pins: Path(path)),
            patch.object(worker.cycle_gate, 'first_cycle_gate', side_effect=ValueError('CPU mocked incomplete cycle')),
            patch.object(worker.benchmark, 'prepare') as prepare):
            with self.assertRaisesRegex(ValueError, 'incomplete cycle'): worker.preflight(artifact / 'manifest.json')
            prepare.assert_not_called()
        for key, wrong in (('checkpoint_loads', 1), ('production_admission', True), ('exports', 1),
            ('input_consumption', True), ('selected_original_calls', 5), ('kind', 'resum_native_K6_restore_parent_v1')):
            with (patch.object(worker.controls, 'read_json', return_value={**manifest, key: wrong}),
                patch.object(worker.cycle_gate, 'first_cycle_gate') as cycle):
                with self.assertRaises(ValueError): worker.preflight(artifact / 'manifest.json')
                cycle.assert_not_called()

    def test_final_namespace_one_unchanged_initializer_no_restore_export_or_step(self):
        for name in ('owned_start', 'run', 'save_gradients', 'reset_branch', 'load_initial_BASE'):
            self.assertIs(getattr(worker, name).__globals__, worker.__dict__)
        tree = ast.parse(Path(worker.__file__).read_text())
        load = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'load_initial_BASE')
        calls = [ast.unparse(n.func) for n in ast.walk(load) if isinstance(n, ast.Call)]
        self.assertEqual(calls.count('learner.factory.make_policy'), 1)
        self.assertEqual(calls.count('learner.factory.init_policy'), 1)
        self.assertNotIn('learner.restore_resume', calls)
        self.assertNotIn('optimizer.step', calls)
        import inspect
        self.assertIn('manual_seed(7)', inspect.getsource(worker.learner.factory.init_policy))
        self.assertEqual(worker._BASE_changes, {'load': 1, 'evidence': 1})
        text = ast.unparse(worker._run_tree)
        self.assertIn('initial_model_loads', text)
        self.assertIn("'checkpoint_loads': 0", text)
        self.assertNotIn('load_checkpoint1(', text)
        self.assertNotIn('published_checkpoint_files_unchanged', text)
        self.assertIn('reset_branch(policy, optimizer, device, cpu_rng, cuda_rng)', text)

    def test_original_native_loss_and_six_call_backward_without_checkpoint_claim(self):
        learner = worker.learner
        records, values, denominators, intervals, advantages = fixture()
        records = [{**r, 'reward': i % 2, 'reward_source': 'synthetic'} for i, r in enumerate(records)]
        rollouts = [learner.old.resum.Rollout.from_dict(r) for r in records]
        policy = CausalToy(); optimizer = torch.optim.AdamW([policy.adapter], lr=1e-5)
        def state(actual): return {'CPU_fixture_lora_B': actual.adapter.detach().to(torch.bfloat16)}
        checksum = learner.adapter_checksum(state(policy))
        selected = [[learner.call_key(*base.selected_schedule(rollouts, advantages, rank)[0][:2])] for rank in range(6)]
        def gather(output, local):
            self.assertEqual(local, selected[0]); output[:] = selected
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); prepared = root / 'prepared.json'; prepared.write_text(json.dumps(records))
            current = root / 'native.json'; current.write_text('{}')
            data = {'plan': base.planner.plan(records, values, denominators, intervals, advantages),
                'rollouts': rollouts, 'advantages': advantages, 'zero_variance': False, 'group_iteration': 1,
                'initial_BASE_diagnostic': True, 'initial_adapter_sha256': checksum, 'prepared_path': prepared,
                'prepared_sha256': learner.old.file_sha256(prepared), 'native_current_path': current,
                'native_current_sha256': learner.old.file_sha256(current)}
            data['cache_selected_keys'] = base.selected_keys(data)
            with (patch.object(learner, '_GROUP', {'denominators': denominators, 'interval_count': intervals}),
                patch.object(learner, '_NATIVE_VALUES', values), patch.object(learner, '_ACCUMULATED', set()),
                patch.object(learner, '_ADAPTER_BEFORE', checksum), patch.object(learner, '_OPTIMIZER_STEPS', 0),
                patch.object(learner, '_ACTIVE_ADMISSION', None), patch.object(learner, '_AUDIT_DIRECTORY', None),
                patch.object(learner, 'CONTRACT', {**learner.CONTRACT, 'policy_factory': 'qat_bf16_recomputed_policy_v25'}),
                patch.object(learner.old.resum, 'adapter_state', side_effect=state),
                patch.object(learner.old, 'frozen_base_fingerprints', return_value={'CPU_fixture': 'same'}),
                patch.object(learner.old, 'assert_frozen_base'),
                patch.object(learner, 'audit_rollout_parity', return_value={'CPU_fixture_not_native': True}) as audit,
                patch.object(base, 'require_replicated_head', return_value={'CPU_fixture_not_FSDP': True}),
                patch.object(torch.distributed, 'get_world_size', return_value=6),
                patch.object(torch.distributed, 'get_rank', return_value=0),
                patch.object(torch.distributed, 'all_gather_object', side_effect=gather),
                patch.object(torch.distributed, 'all_reduce'),
                patch.object(optimizer, 'step', side_effect=AssertionError('Forbidden')) as step):
                result = base.initial_baseline_branch(policy, optimizer, data, 'cpu', root / 'audit', {}, 'baseline')
            self.assertEqual(len(audit.call_args.args[1]), 2)  # Complete original native audit precedes selected backward.
            self.assertEqual(result['training_macro_rounds'], 1)
            self.assertEqual(result['initial_state_updates_completed'], 0)
            self.assertNotIn('checkpoint_updates_completed', result)
            self.assertTrue(result['original_native_objective_loss_exact'])
            self.assertFalse(result['complete_group_backward'])
            self.assertFalse(result['checkpoint_consumption'])
            step.assert_not_called()

    def test_parent_pending_gate_and_runtime_refusal_without_actual_cycle(self):
        args = argparse.Namespace(id='RESUMBASECACHECPUTEST', execute=False,
            first_cycle_receipt=None, first_cycle_receipt_sha=None)
        pins = {str(Path(parent.__file__).relative_to(parent.R)): parent.p.sha(Path(parent.__file__))}
        with patch.object(parent, 'source_pins', return_value=pins):
            manifest, receipt = parent.build(args)
            self.assertIsNone(manifest); self.assertFalse(receipt['launch_admitted'])
            self.assertFalse(receipt['complete_cycle_verified'])
            args.execute = True
            with self.assertRaisesRegex(RuntimeError, 'completed first-cycle'): parent.build(args)
            args.execute = False; args.id = 'RESUMEXACTPREFIX1'
            with self.assertRaisesRegex(RuntimeError, 'separate BASE'): parent.build(args)


if __name__ == '__main__':
    unittest.main(verbosity=2)
