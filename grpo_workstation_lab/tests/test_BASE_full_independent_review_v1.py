"""Independent CPU source/gate fixtures; no actual control admission is asserted."""
import argparse
import ast
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import BASE_cache_resolved_control_gate_v1 as gate
import launch_qat_native_marlin_BASE_full_parent_v1 as parent
import qat_native_marlin_BASE_full_worker_v1 as worker
import qat_native_marlin_BASE_full_comparison_v1 as api


class IndependentFullCPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')

    def control_fixture(self):
        artifact = LAB / 'experiments/RESUMBASECACHECONTROLCPUREVIEW'
        link = lambda path, sha='b'*64: {'path': str(path), 'sha256': sha}
        spec = link(LAB / 'reports/CPU_ONLY_resolved_control_fixture.json')
        packet = gate.proof.load(gate.PACKET)
        owner = {'unit': 'grpo-lab-resumbasecachecontrolcpureview.service',
            'control_group': '/CPU_ONLY/grpo-lab-resumbasecachecontrolcpureview.service',
            'invocation_id': 'CPU_ONLY-owner'}
        manifest = {'resource_request': {'artifact_root': str(artifact)}, 'kind': 'qat_native_marlin_BASE_repeat_control_parent_v1',
            'id': artifact.name, 'unit': owner['unit'], 'comparison_branches': list(gate.BRANCHES),
            'partial_workload': True, 'selected_original_calls': 6, 'optimizer_steps': 0, 'exports': 0,
            'input_consumption': False, 'candidate_checkpoint_consumption': False,
            'source_sha256': packet['source_sha256'], 'control_deterministic_algorithms': True,
            'control_deterministic_warn_only': False, 'command': ['CUBLAS_WORKSPACE_CONFIG=:4096:8'],
            'first_cycle_receipt': {'CPU_fixture': True}}
        verdict = {'kind': 'ROOT_BASE_cache_resolved_control_verdict_v1', 'status': 'pass',
            'current_boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'root_control_resolved_for_full_zero_step_diagnostic': True, 'resolution': 'CPU fixture only',
            'production_admission': False, 'comparison_tolerance': None,
            'control_candidate_packet': link(gate.PACKET, gate.PACKET_SHA),
            'independent_control_source_review': link(gate.REVIEW, gate.REVIEW_SHA),
            'manifest': link(artifact / 'manifest.json'), 'parent_owned': link(artifact / 'parent_owned_v1.json'),
            'branch_backend': {'control_deterministic_algorithms': True, 'control_deterministic_warn_only': False,
                'attention_backend': 'unchanged_forced_EFFICIENT_ATTENTION'}, 'rank_results': {}, 'raw_outcome': {}}
        lookup = {spec['path']: verdict, verdict['manifest']['path']: manifest, verdict['parent_owned']['path']: owner}
        original = gate.proof.load(LAB / 'experiments/RESUMBASECACHEPARTIAL1/rank_0_result.json')
        for rank in range(6):
            result = {'rank': rank, 'manifest_sha256': verdict['manifest']['sha256'],
                'source_sha256': manifest['source_sha256'], 'invocation_id': owner['invocation_id'],
                'worker_cgroup': '0::' + owner['control_group'], 'comparison_control': True,
                'control_deterministic_algorithms': True, 'branch_order': list(gate.BRANCHES),
                'initial_BASE_diagnostic': True, 'partial_workload': True, 'selected_original_calls': 6,
                'optimizer_steps': 0, 'exports': 0, 'checkpoint_loads': 0, 'input_consumption': False,
                'candidate_checkpoint_consumption': False, 'CPU_CUDA_RNG_exact': True, 'AdamW_state_unchanged': True,
                'historical_input_files_unchanged': True, 'complete_group_backward': False,
                'complete_cycle_verified': False, 'full_K6_speed_qualification': False, 'branches': {},
                'gradient_comparisons': {name: {'comparison_tolerance': None, 'production_admission': False,
                    'all_six_ranks_exact_equal': True, 'global_unequal_elements': 0,
                    'global_max_abs_difference': 0., 'global_relative_l2_difference': 0.,
                    'global_cosine_similarity': 1., 'global_elements': 43827200} for name in gate.PAIRS}}
            for name in gate.BRANCHES:
                branch = copy.deepcopy(original['branches']['baseline'])
                branch.update(branch=name, control_deterministic_algorithms=True,
                    control_deterministic_warn_only=False)
                branch['diagnostic_gradients']['path'] = str(artifact / name / f'gradients-rank{rank}.safetensors')
                branch['diagnostic_gradients']['sha256'] = 'c'*64
                result['branches'][name] = branch
            row = link(artifact / f'rank_{rank}_result.json')
            verdict['rank_results'][str(rank)] = row; lookup[row['path']] = result
            verdict['raw_outcome'][str(rank)] = gate.raw_outcome(result)
        return spec, verdict, lookup

    def checked_fixture(self, lookup):
        original = gate.proof.checked
        return lambda link: lookup[link['path']] if link['path'] in lookup else original(link)

    def test_actual_gate_requires_all6_and_all3_exact_pairs_original_owner_backend_and_raw_outcomes(self):
        spec, verdict, lookup = self.control_fixture()
        original_sha = gate.proof.sha
        def sha(path):
            if str(path) in lookup: return 'b'*64
            return 'c'*64 if Path(path).name.startswith('gradients-rank') else original_sha(path)
        with (patch.object(gate.proof, 'checked', side_effect=self.checked_fixture(lookup)),
                patch.object(gate.proof, 'sha', side_effect=sha),
                patch.object(gate.common, 'first_cycle_gate', return_value={'CPU_fixture': True})):
            result = gate.verify(spec)
            self.assertFalse(result['production_admission']); self.assertFalse(result['full_K6_speed_qualification'])
            rank5 = verdict['rank_results'].pop('5')
            with self.assertRaisesRegex(ValueError, 'All6'): gate.verify(spec)
            verdict['rank_results']['5'] = rank5
            rank = lookup[rank5['path']]
            original_invocation = rank['invocation_id']; rank['invocation_id'] = 'wrong'
            with self.assertRaisesRegex(ValueError, 'same-state'): gate.verify(spec)
            rank['invocation_id'] = original_invocation
            rank['control_deterministic_algorithms'] = False
            with self.assertRaisesRegex(ValueError, 'same-state'): gate.verify(spec)
            rank['control_deterministic_algorithms'] = True
            branch = rank['branches']['whole_cpu_cache']
            branch['control_deterministic_warn_only'] = True
            with self.assertRaisesRegex(ValueError, 'native audit'): gate.verify(spec)
            branch['control_deterministic_warn_only'] = False
            manifest = lookup[verdict['manifest']['path']]
            manifest['command'] = []
            with self.assertRaisesRegex(ValueError, 'COMMON branch backend'): gate.verify(spec)
            manifest['command'] = ['CUBLAS_WORKSPACE_CONFIG=:4096:8']
            gradient_path = branch['diagnostic_gradients']['path']
            branch['diagnostic_gradients']['path'] = str(Path(gradient_path).parent / 'wrong.safetensors')
            with self.assertRaisesRegex(ValueError, 'named unclipped local gradient'): gate.verify(spec)
            branch['diagnostic_gradients']['path'] = gradient_path
            for pair in gate.PAIRS:
                saved = copy.deepcopy(rank['gradient_comparisons'][pair])
                rank['gradient_comparisons'][pair]['all_six_ranks_exact_equal'] = False
                verdict['raw_outcome']['5'] = gate.raw_outcome(rank)
                with self.assertRaisesRegex(ValueError, 'Raw gradients'): gate.verify(spec)
                rank['gradient_comparisons'][pair] = saved
            verdict['raw_outcome']['5'] = {'CPU_wrong_raw': True}
            with self.assertRaisesRegex(ValueError, 'exact actual all6 raw'): gate.verify(spec)

    def test_real_execute_main_with_actual_sealed_packet_refuses_before_any_runtime_without_verdict(self):
        with (patch.object(sys, 'argv', ['CPU_review', '--execute', '--parent-packet-sha',
                '63a0a49e3f024a788e9601568d5e7f8843c5a99105c5d094d7e3a030e20857d4',
                '--id', 'RESUMBASECACHEFULLCPUREVIEW']), patch.object(parent, 'execute') as execute,
                self.assertRaisesRegex(RuntimeError, 'resolved-current-boot')):
            parent.main()
        execute.assert_not_called()

    def test_complete_backward_and_timing_effective_namespaces_do_not_change_original_math(self):
        self.assertIs(api._full_backward.__globals__, api.__dict__)
        self.assertIs(api.effective_schedule, api.initial.partial.baseline.effective_schedule)
        for name in ('owned_start', 'load_initial_BASE', 'reset_branch', 'compare_gradients', '_full_run'):
            self.assertIs(getattr(worker, name).__globals__, worker.__dict__)
        tree = worker._run_tree
        text = ast.unparse(tree)
        loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For) and ast.unparse(n.target) == 'branch')
        self.assertEqual(ast.literal_eval(loop.iter), ('baseline', 'whole_cpu_cache'))
        calls = ast.unparse(loop)
        self.assertLess(calls.index('whole_branch_started'), calls.index('reset_branch'))
        self.assertLess(calls.index('save_gradients'), calls.index('whole_branch_wall_seconds'))
        self.assertLess(calls.index('atomic_new_json'), calls.index('whole_branch_wall_seconds'))
        self.assertIn('charged = wall + (loaded - started)', text)
        self.assertEqual(text.count('load_initial_BASE('), 1)
        self.assertNotIn('optimizer.step(', text)
        for field in ('full_K6_speed_qualification', 'end_to_end_half_elapsed_verified'):
            self.assertIn(repr(field) + ': False', text)


if __name__ == '__main__': unittest.main(verbosity=2)
