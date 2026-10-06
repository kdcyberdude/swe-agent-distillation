"""Five bounded CPU caller/admission checks; no actual operand payload/CUDA."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import FunctionType
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import persistent_MLP_input_vjp_component_v1 as c
import launch_persistent_MLP_input_vjp_component_parent_v1 as p
from qat_bf16_reduction_scope_v1 import full_precision_bf16_reduction


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())
    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def test_real_metadata_preflight_no_payload_and_wrong_scope_refusals(self):
        original = c.shared.digest
        def metadata_only(path):
            self.assertNotEqual(Path(path).suffix, '.bf16')
            self.assertNotEqual(Path(path).name, 'model.safetensors')
            return original(path)
        with patch.object(c.shared, 'digest', side_effect=metadata_only):
            manifest, receipt = c.preflight(c.CONFIG)
        self.assertEqual(c.CASES, (1, 1024, 575)); self.assertEqual(receipt['total_bytes'], 693633024)
        bad_rows = []
        for section, key, value in (('component_contract', 'cases', [1, 1024]),
                ('resource_request', 'physical_gpu_indices', [0]),
                ('actual_dense_inputs', 'sha256', '0' * 64)):
            row = copy.deepcopy(manifest); row[section][key] = value; bad_rows.append(row)
        row = copy.deepcopy(manifest); row['command'][-3] = 'old_worker.py'; bad_rows.append(row)
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            target = Path(directory) / 'metadata.json'
            for row in bad_rows:
                target.write_text(json.dumps(row))
                with self.assertRaises(RuntimeError): c.preflight(target)

    def test_actual_owner_header_refuses_before_component_CUDA_query(self):
        gate = FunctionType(c.execution_gate.__code__, {**c.execution_gate.__globals__, 'preflight': lambda _: ({}, None)})
        with patch.dict(c.run_component.__globals__, execution_gate=gate), \
                patch.dict(os.environ, QAT_LAB_GPU_LEASE='1', CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='0', WORLD_SIZE='1'), \
                patch.object(torch.cuda, 'device_count', side_effect=AssertionError('CUDA queried before owner admission')):
            with self.assertRaisesRegex(RuntimeError, 'Root-owned exact GPU lease'): c.run_component(c.OUT / 'manifest.json')
        self.assertIs(c.execution_gate.__globals__['preflight'], c.preflight)
        self.assertIs(c.run.__globals__['_run'], c.run_component)
        self.assertIs(c.ownership.mapped_dense, c.run_component.__globals__['ownership'].mapped_dense)

    def test_complete_raw_byte_gate_signed_zero_nonfinite_and_late_peak(self):
        reference = {name: torch.zeros(1, 2, dtype=torch.bfloat16) for name in c.CONTRACT['outputs']}
        actual = {key: value.clone() for key, value in reference.items()}
        actual['gate_input_gradient'][0, 0] = -0.0
        check = c.output_checks(reference, actual)['gate_input_gradient']
        self.assertTrue(check['exact_equal']); self.assertFalse(check['raw_bytes_exact'])
        self.assertEqual(check['raw_changed_values'], 1)
        self.assertIsNone(check['relative_l2']); self.assertIsNone(check['cosine'])
        nonzero = {key: torch.ones_like(value) for key, value in reference.items()}
        identical = c.output_checks(nonzero, nonzero)['gate_input_gradient']
        self.assertEqual(identical['relative_l2'], 0.); self.assertEqual(identical['cosine'], 1.)
        with self.assertRaisesRegex(RuntimeError, 'All two producers'): c.output_checks(reference, {'sum_input_gradient': actual['sum_input_gradient']})
        actual['up_input_gradient'][0, 1] = float('nan')
        with self.assertRaisesRegex(RuntimeError, 'finite BF16'): c.output_checks(reference, actual)
        with self.assertRaisesRegex(RuntimeError, 'peak exceeded'):
            c.require_cuda_peak({'peak_allocated_bytes': 1, 'peak_reserved_bytes': 4 * 2**30 + 1})
        with self.assertRaisesRegex(RuntimeError, 'whole original owner8GiB'):
            c.ownership.ownership.require_memory({'cgroup': '/sys/fs/cgroup/test', 'max_bytes': 8 * 2**30,
                'current_bytes': 1, 'peak_bytes': 8 * 2**30 + 1}, {'control_group': '/test'})

    def test_effective_measured_API_timing_profile_and_original_CPU_math(self):
        gradients = (torch.ones(1, 2, dtype=torch.bfloat16), torch.ones(1, 2, dtype=torch.bfloat16))
        weights = (torch.ones(2, 5376, dtype=torch.bfloat16), torch.ones(2, 5376, dtype=torch.bfloat16))
        events = []
        original = c.backend.input_vjp_pair
        def adapter(*args, enabled):
            # CPU-only caller fixture; enabled GPU computation is not simulated/qualified.
            events.append(enabled); return original(*args, enabled=False)
        with full_precision_bf16_reduction(), patch.object(torch, 'are_deterministic_algorithms_enabled', return_value=True), \
                patch.object(torch, 'is_deterministic_algorithms_warn_only_enabled', return_value=False), \
                patch.object(torch.cuda, 'synchronize'), patch.object(torch.cuda, 'reset_peak_memory_stats'), \
                patch.object(torch.cuda, 'max_memory_allocated', return_value=100), \
                patch.object(torch.cuda, 'max_memory_reserved', return_value=200), \
                patch.dict(c.measured.__globals__, memory_snapshot=lambda: {'CPU_fixture_only': True}), \
                patch.object(c.time, 'monotonic', side_effect=[10., 12., 20., 23.]), \
                patch.object(c.backend, 'input_vjp_pair', side_effect=adapter):
            before, timing, profile = c.measured(gradients, weights, torch.device('cpu'), False)
            candidate, second, proof = c.measured(gradients, weights, torch.device('cpu'), True)
        self.assertEqual(events, [False, True]); self.assertEqual(timing['seconds'], 2.); self.assertEqual(second['seconds'], 3.)
        self.assertEqual(profile['mode'], 'original_torch'); self.assertFalse(proof['independent_raw_counter_capture'])
        self.assertTrue(proof['actual_source_bound_completion_host_guard_passed'])
        for row in c.output_checks(before, candidate).values(): self.assertTrue(row['raw_bytes_exact'])
        self.assertIn('counter D2H', timing['scope'])

    def test_parent_actual_dry_build_typed_review_and_effective_bindings(self):
        config = p.controls.load(p.CONFIG)
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            packet = Path(directory) / 'packet.json'; review = Path(directory) / 'review.json'
            packet.write_text(json.dumps({'CPU_tests_passed': 5, 'CUDA_initialized': False,
                'kind': 'persistent_MLP_input_vjp_component_v1_CPU_candidate', 'config_sha256': p.p.sha(p.CONFIG),
                'source_sha256': config['source_sha256'], 'execution_source_sha256': config['source_sha256']}))
            output = io.StringIO()
            with patch.dict(p.main.__globals__, PACKET=packet, live_preflight=lambda _: self.fail('Unexpected live action')), \
                    patch.object(sys, 'argv', ['CPU_dry']), contextlib.redirect_stdout(output): p.main()
            result = json.loads(output.getvalue()); self.assertTrue(result['CPU_dry_only'])
            self.assertEqual(result['id'], c.IDENT); self.assertEqual(result['resource_request']['ports'], [29812])
            row = {'kind': 'persistent_MLP_input_vjp_component_v1_independent_source_review', 'status': 'pass_CPU_source_scope_only',
                'independent_review': True, 'source_sha256': config['source_sha256'],
                'reviewed_packet': {'path': str(packet), 'sha256': p.p.sha(packet)}}
            gate = FunctionType(p.review_gate.__code__, {**p.review_gate.__globals__, 'PACKET': packet})
            review.write_text(json.dumps(row)); gate({'path': str(review), 'sha256': p.p.sha(review)})
            review.write_text(json.dumps({**row, 'independent_review': False}))
            with self.assertRaises(RuntimeError): gate({'path': str(review), 'sha256': p.p.sha(review)})
        self.assertIs(p.build.__globals__['probe'], c)
        self.assertIs(p.main.__globals__['build'], p.build)
        self.assertIs(p.main.__globals__['review_gate'], p.review_gate)


if __name__ == '__main__': unittest.main()
