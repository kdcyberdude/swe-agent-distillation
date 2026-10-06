"""Focused repeat-control admission/backend restoration checks; CUDA hidden."""
import argparse
import ast
import copy
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G / 'adapters'), str(G / 'orchestration')]
import qat_native_marlin_BASE_repeat_control_comparison_v1 as api
import qat_native_marlin_BASE_repeat_control_worker_v1 as worker
import launch_qat_native_marlin_BASE_repeat_control_parent_v1 as parent


class RepeatControlChecks(unittest.TestCase):
    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_full_proof_and_six_original_calls_are_unchanged(self):
        group = G / 'experiments/FRESHHEADK6FASTAPI5BOOT3'
        inputs = api.prepare(group / 'prepared_rollouts.json', group / 'preparation_proof.json',
            group / 'native_current_head_values_v1/native_current_values.json')
        self.assertEqual(inputs['plan']['original_calls'], 144)
        self.assertEqual(worker.learner._GROUP['actions'], 61527)
        self.assertEqual(worker.learner._GROUP['interval_count'], 13)
        self.assertEqual(len(worker.learner._NATIVE_VALUES), 144)
        self.assertEqual(len(inputs['cache_selected_keys']), 6)
        for rank in range(6):
            original = api.original.partial.baseline.effective_schedule(inputs['rollouts'], inputs['advantages'], rank)
            self.assertEqual(api.original.selected_schedule(inputs['rollouts'], inputs['advantages'], rank),
                [next(entry for entry in original if entry[3])])
        self.assertEqual([r.reward for r in inputs['rollouts']], [1., 1., 0., 1., 0., 0.])

    def test_common_mode_restores_prior_flags_on_failure_and_refuses_missing_workspace(self):
        prior = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
        def interrupted(path):
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
            raise RuntimeError('CPU control interrupted')
        with (patch.object(worker.controls, 'read_json', return_value={'control_deterministic_algorithms': True}),
            patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}),
            patch.object(worker, '_control_run', side_effect=interrupted)):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'): worker.run(Path('/CPU/control.json'))
        self.assertEqual((torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled()), prior)
        with (patch.object(worker.controls, 'read_json', return_value={'control_deterministic_algorithms': True}),
            patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':16:8'}),
            patch.object(worker, '_control_run') as body):
            with self.assertRaisesRegex(ValueError, 'workspace'): worker.run(Path('/CPU/control.json'))
            body.assert_not_called()

    def test_same_backend_and_all240_buffer_equality_cover_baseline_repeat(self):
        requested = torch.are_deterministic_algorithms_enabled()
        inputs = {'control_deterministic_algorithms': requested}
        prototype = {'cache_profile': {'prepared_buffers': {'CPU_fixture': 'same'}},
            'actual_learner_selected_forward_outputs': [{'CPU_fixture': 'same'}]}
        old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(requested, warn_only=False)
        try:
            with patch.object(api.original, 'run_branch', side_effect=lambda *args: copy.deepcopy(prototype)) as original:
                results = [api.run_branch(None, None, inputs, 'cpu', None, {}, name) for name in api.BRANCHES]
            self.assertEqual([call.args[-1] for call in original.call_args_list], ['baseline', 'baseline', 'whole_cpu_cache'])
            self.assertTrue(results[1]['all240_buffers_match_baseline0'])
            self.assertTrue(results[2]['selected_outputs_exact_equal_to_baseline0'])
            self.assertTrue(all(r['cause_isolated'] is False and r['new_gradient_tolerance'] is None for r in results))
            bad = {**prototype, 'cache_profile': {'prepared_buffers': {'CPU_fixture': 'changed'}}}
            with patch.object(api.original, 'run_branch', return_value=bad):
                with self.assertRaisesRegex(RuntimeError, 'all240'): api.run_branch(None, None, inputs, 'cpu', None, {}, 'baseline1')
            with patch.object(api.original, 'run_branch') as original:
                with self.assertRaisesRegex(ValueError, 'Exactly'): api.run_branch(None, None, inputs, 'cpu', None, {}, 'retry')
                inputs['control_deterministic_algorithms'] = not requested
                with self.assertRaisesRegex(ValueError, 'identical'): api.run_branch(None, None, inputs, 'cpu', None, {}, 'baseline0')
                original.assert_not_called()
        finally:
            torch.use_deterministic_algorithms(requested, warn_only=old_warn)

    def test_one_initializer_three_branches_no_step_export_or_tolerance(self):
        for name in ('owned_start', '_control_run', 'save_gradients', 'reset_branch', 'load_initial_BASE'):
            self.assertIs(getattr(worker, name).__globals__, worker.__dict__)
        text = ast.unparse(worker._run_tree)
        loops = [node for node in ast.walk(worker._run_tree) if isinstance(node, ast.For)
            and ast.unparse(node.target) == 'branch']
        self.assertEqual(len(loops), 1)
        self.assertEqual(ast.unparse(loops[0].iter), "('baseline0', 'baseline1', 'whole_cpu_cache')")
        self.assertEqual(text.count('load_initial_BASE('), 1)
        self.assertNotIn('load_checkpoint1(', text)
        self.assertNotIn('optimizer.step(', text)
        self.assertNotIn('export_adapter(', text)
        self.assertIn('reset_branch(policy, optimizer, device, cpu_rng, cuda_rng)', text)
        self.assertIn("'baseline0_vs_baseline1'", text)
        self.assertIn("'baseline1_vs_cache'", text)
        self.assertIn("'baseline0_vs_cache'", text)
        self.assertIn("'gradient_comparisons'", text)

    def test_prior_negative_receipt_cannot_be_rewritten_as_gradient_pass(self):
        prior = worker.controls.read_json(parent.PRIOR)
        manifest = {'control_deterministic_algorithms': False, 'control_deterministic_warn_only': False,
            'prior_comparison': {'path': str(parent.PRIOR), 'sha256': parent.PRIOR_SHA},
            'source_sha256': {str(parent.PRIOR.relative_to(parent.R)): parent.PRIOR_SHA}}
        with (patch.object(worker, '_original_control_preflight', return_value=(manifest, {}, {})),
            patch.object(worker.controls, 'read_json', return_value=prior)):
            _, _, inputs = worker.preflight(Path('/CPU/control.json'))
            self.assertFalse(inputs['control_deterministic_algorithms'])
        changed = copy.deepcopy(prior)
        changed['gradient_comparison']['all_six_ranks_exact_equal'] = True
        with (patch.object(worker, '_original_control_preflight', return_value=(manifest, {}, {})),
            patch.object(worker.controls, 'read_json', return_value=changed)):
            with self.assertRaisesRegex(ValueError, 'Preserve actual'): worker.preflight(Path('/CPU/control.json'))

    def test_parent_refuses_missing_first_cycle_and_keeps_control_variant_explicit(self):
        args = argparse.Namespace(id='RESUMBASECACHEREPEATCPU', execute=False,
            first_cycle_receipt=None, first_cycle_receipt_sha=None, deterministic_algorithms=False)
        pins = {str(Path(parent.__file__).relative_to(parent.R)): parent.p.sha(Path(parent.__file__))}
        with patch.object(parent, 'source_pins', return_value=pins):
            manifest, receipt = parent.build(args)
            self.assertIsNone(manifest); self.assertFalse(receipt['launch_admitted'])
            args.execute = True
            with self.assertRaisesRegex(RuntimeError, 'completed first-cycle'): parent.build(args)
            args.execute = False; args.id = 'RESUMBASECACHEPARTIAL2'
            with self.assertRaisesRegex(RuntimeError, 'separate BASE'): parent.build(args)
        text = ast.unparse(parent._build_tree)
        self.assertIn('29803', text)
        self.assertIn("'timeout_seconds': 1800", text)
        self.assertIn("'control_deterministic_algorithms': args.deterministic_algorithms", text)
        self.assertIn("'CUBLAS_WORKSPACE_CONFIG=:4096:8'", text)
        self.assertIn("'cause_isolated': False", text)


if __name__ == '__main__': unittest.main(verbosity=2)
