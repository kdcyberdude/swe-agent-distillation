"""CPU-only selected-call controls and source binding; fixtures are not GPU proof."""
import ast
import copy
import inspect
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import short_local_head8_six_call_comparison_v1 as comparison
import short_local_head8_six_call_worker_v1 as worker
import launch_short_local_head8_six_call_parent_v1 as parent


class Head8SixCall(unittest.TestCase):
    def setUp(self):
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized()
        self.prior = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True, warn_only=False)
        self.environment = patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}); self.environment.start()

    def tearDown(self):
        self.environment.stop(); torch.use_deterministic_algorithms(self.prior[0], warn_only=self.prior[1])
        self.assertFalse(torch.cuda.is_initialized())

    def policy(self):
        config = SimpleNamespace(_attn_implementation=comparison.attention.baseline.NAME)
        layers = [SimpleNamespace(self_attn=SimpleNamespace(config=config)) for _ in range(60)]
        return SimpleNamespace(config=config, text_model=SimpleNamespace(layers=layers))

    def test_original_runtime_core_globals_and_exact_label_only_AST_changes(self):
        old = worker._head8_worker_template
        for name in ('run', 'owned_start', 'load_initial_BASE', 'compare_gradients', 'reset_branch'):
            self.assertIs(getattr(worker, name).__code__, getattr(old, name).__code__)
            self.assertIs(getattr(worker, name).__globals__, worker.__dict__)
        self.assertIs(worker.state_summary, old.state_summary)
        self.assertIs(parent.execute.__code__, parent._head8_parent_template.execute.__code__)
        self.assertIs(parent.execute.__globals__, parent.__dict__)
        expected = copy.deepcopy(old._run_tree)
        for node in ast.walk(expected):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and 'cache' in node.value:
                node.value = node.value.replace('whole_cpu_cache', 'short_local_head8').replace('cache', 'head8')
        self.assertEqual(ast.dump(expected, include_attributes=False), ast.dump(worker._run_tree, include_attributes=False))
        text = ast.unparse(worker._run_tree)
        self.assertNotIn('optimizer.step(', text)
        self.assertIn('owned_start(path)', text)
        owned = ast.unparse(worker._owned)
        self.assertLess(owned.index('preflight(path)'), owned.index('torch.cuda.set_device'))
        self.assertIs(comparison.prepare, comparison.original.prepare)
        self.assertIs(comparison.selected_schedule, comparison.original.selected_schedule)
        self.assertEqual(worker._preflight_changes, dict.fromkeys(worker._preflight_changes, 1))
        self.assertEqual(parent._build_changes, dict.fromkeys(parent._build_changes, 1))

    def test_only_candidate_config_selection_and_restore_on_exception(self):
        policy = self.policy()
        for branch in comparison.BRANCHES:
            with patch.object(comparison.attention, 'register_training_backend', return_value=comparison.attention.NAME):
                with self.subTest(branch=branch), self.assertRaisesRegex(RuntimeError, 'CPU intentional'):
                    with comparison.attention_scope(policy, branch):
                        self.assertEqual(policy.config._attn_implementation,
                            comparison.attention.NAME if branch == 'short_local_head8' else comparison.attention.baseline.NAME)
                        raise RuntimeError('CPU intentional')
                self.assertEqual(policy.config._attn_implementation, comparison.attention.baseline.NAME)
        policy.text_model.layers.pop()
        with self.assertRaisesRegex(ValueError, 'full60'): 
            with comparison.attention_scope(policy, 'baseline0'): pass
        policy = self.policy(); policy.config._attn_implementation = 'UNKNOWN_DRIFT'
        with self.assertRaisesRegex(ValueError, 'unchanged V8'):
            with comparison.attention_scope(policy, 'short_local_head8'): pass

    def test_exact_same_original_branch_storage_call_and_firstcall_selection_refusals(self):
        policy, inputs = self.policy(), {'control_deterministic_algorithms': True, 'rollouts': 'CPU_fixture', 'advantages': 'CPU_fixture'}
        schedule = [(None, SimpleNamespace(input_ids=[1, 2, 3]), .5, True)]
        outputs = [{'CPU_original_selected_output_fixture': True}]
        result = {'cache_profile': {'prepared_buffers': ['CPU_original_buffers_fixture']},
            'actual_learner_selected_forward_outputs': outputs}
        def original_branch(*arguments):
            self.assertEqual(arguments[-1], 'baseline')
            return copy.deepcopy(result)
        with patch.object(comparison, 'selected_schedule', return_value=schedule), \
                patch.object(comparison.original, 'run_branch', side_effect=original_branch) as original, \
                patch.object(comparison.attention, 'register_training_backend', return_value=comparison.attention.NAME):
            rows = [comparison.run_branch(policy, None, inputs, 'cpu', None, {}, branch) for branch in comparison.BRANCHES]
            self.assertEqual(original.call_count, 3)
            self.assertFalse(rows[0]['selected_outputs_exact_equal_to_baseline0'])
            self.assertTrue(rows[1]['selected_outputs_exact_equal_to_baseline0'])
            self.assertTrue(rows[2]['selected_outputs_exact_equal_to_baseline0'])
            self.assertTrue(all(row['whole_CPU_cache_enabled'] is False and row['production_admission'] is False for row in rows))
        for bad in ([], [(None, SimpleNamespace(input_ids=[0] * 16385), .5, True)],
            [(None, SimpleNamespace(input_ids=[1]), .5, False)], schedule + schedule):
            with patch.object(comparison, 'selected_schedule', return_value=bad), \
                    patch.object(comparison.original, 'run_branch', side_effect=AssertionError('Must refuse before BWD')):
                with self.assertRaisesRegex(ValueError, 'Prespecified'):
                    comparison.run_branch(policy, None, inputs, 'cpu', None, {}, 'short_local_head8')

    def test_mandatory_independent_source_review_before_actual_control_or_CUDA(self):
        packet_spec = {'path': str(worker.CPU_PACKET), 'sha256': 'a' * 64}
        packet = {'kind': 'short_local_head8_six_call_v1_CPU_candidate', 'CPU_checks_status': 'pass',
            'CUDA_initialized': False, 'source_sha256': {}}
        manifest = {'head8_CPU_candidate': packet_spec, 'independent_head8_source_review': 'CPU_fixture'}
        review = {'kind': 'short_local_head8_six_call_v1_independent_source_review', 'status': 'pass',
            'independent_review': False, 'source_sha256': {}, 'reviewed_packet': packet_spec}
        with patch.object(worker.controls, 'read_json', return_value=manifest), \
                patch.object(worker.native, 'checked', side_effect=[packet, review]), \
                patch.object(worker.control_gate, 'verify', side_effect=AssertionError('Must refuse before actual gate')), \
                patch.object(torch.cuda, 'set_device', side_effect=AssertionError('No CUDA')):
            with self.assertRaisesRegex(ValueError, 'independent'): worker.preflight('CPU_fixture_path')
        with patch.object(torch.cuda, 'is_initialized', return_value=True), self.assertRaisesRegex(ValueError, 'precede CUDA'):
            worker.preflight('CPU_fixture_path')
        with patch.object(torch.cuda, 'set_device', side_effect=AssertionError('No CUDA')), self.assertRaises(FileNotFoundError):
            worker.run(LAB / 'experiments/CPU_MISSING_HEAD8_CONTROL/manifest.json')

    def test_bounded_dry_parent_no_actual_control_or_review_cannot_execute(self):
        args = SimpleNamespace(execute=False, resolved_control_verdict=None, independent_review=None)
        manifest, ready = parent.build(args)
        self.assertIsNone(manifest)
        self.assertEqual((ready['host_RAM_bound_GiB'], ready['cpu_threads'], ready['timeout_seconds']), (192, 24, 1800))
        self.assertEqual(ready['comparison_branches'], ['baseline0', 'baseline1', 'short_local_head8'])
        self.assertTrue(ready['all_long_contexts_original_V8'])
        self.assertFalse(ready['launch_admitted']); self.assertFalse(ready['production_admission'])
        args.execute = True
        with self.assertRaises((ValueError, RuntimeError)): parent.build(args)
        self.assertEqual(parent.p.sha(Path(worker.control_gate.__file__)), parent.CONTROL_GATE_SHA)


if __name__ == '__main__': unittest.main()
