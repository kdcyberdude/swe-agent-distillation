"""Independent CPU checks for the optional head8 control, never GPU evidence."""
import copy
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


class IndependentControlChecks(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')
        self.assertFalse(torch.cuda.is_initialized())
        self.previous = (torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled())
        torch.use_deterministic_algorithms(True, warn_only=False)
        self.workspace = patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'})
        self.workspace.start()

    def tearDown(self):
        self.workspace.stop()
        torch.use_deterministic_algorithms(self.previous[0], warn_only=self.previous[1])
        self.assertFalse(torch.cuda.is_initialized())

    def test_all61_distinct_attention_configs_restore_after_failure_and_drift_refuses(self):
        configs = [SimpleNamespace(_attn_implementation=comparison.attention.baseline.NAME)
                   for _ in range(61)]
        policy = SimpleNamespace(config=configs[0], text_model=SimpleNamespace(layers=[
            SimpleNamespace(self_attn=SimpleNamespace(config=config)) for config in configs[1:]]))
        with patch.object(comparison.attention, 'register_training_backend',
                          return_value=comparison.attention.NAME):
            with self.assertRaisesRegex(RuntimeError, 'peer failure'):
                with comparison.attention_scope(policy, 'short_local_head8'):
                    self.assertTrue(all(c._attn_implementation == comparison.attention.NAME for c in configs))
                    raise RuntimeError('peer failure')
        self.assertTrue(all(c._attn_implementation == comparison.attention.baseline.NAME for c in configs))
        configs[31]._attn_implementation = 'drift'
        with patch.object(comparison.attention, 'register_training_backend',
                          side_effect=AssertionError('Must refuse before mutation')):
            with self.assertRaisesRegex(ValueError, 'unchanged V8'):
                with comparison.attention_scope(policy, 'short_local_head8'):
                    pass

    def test_each_common_mode_violation_refuses_before_selected_call_work(self):
        inputs = {'control_deterministic_algorithms': True}
        for deterministic, warn, workspace in [(False, False, ':4096:8'),
                (True, True, ':4096:8'), (True, False, ':16:8')]:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn)
            with self.subTest(mode=(deterministic, warn, workspace)), \
                    patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': workspace}), \
                    patch.object(comparison, 'selected_schedule',
                        side_effect=AssertionError('Must refuse before scheduling')):
                with self.assertRaisesRegex(ValueError, 'strict COMMON'):
                    comparison.run_branch(None, None, inputs, 'cpu', None, {}, 'short_local_head8')

    def test_nonindependent_wrongpacket_and_changedsource_review_refuse_before_actual_gate(self):
        spec = {'path': str(worker.CPU_PACKET), 'sha256': 'a' * 64}
        packet = {'kind': 'short_local_head8_six_call_v1_CPU_candidate',
            'CPU_checks_status': 'pass', 'CUDA_initialized': False, 'source_sha256': {'source': 'b' * 64}}
        base = {'kind': 'short_local_head8_six_call_v1_independent_source_review',
            'status': 'pass', 'independent_review': True, 'source_sha256': packet['source_sha256'],
            'reviewed_packet': spec}
        manifest = {'head8_CPU_candidate': spec, 'independent_head8_source_review': 'CPU peer fixture'}
        for change in [{'independent_review': False}, {'reviewed_packet': {**spec, 'sha256': 'c' * 64}},
                       {'source_sha256': {'source': 'd' * 64}}]:
            review = {**copy.deepcopy(base), **change}
            with self.subTest(change=change), patch.object(worker.controls, 'read_json', return_value=manifest), \
                    patch.object(worker.native, 'checked', side_effect=[packet, review]), \
                    patch.object(worker.control_gate, 'verify',
                        side_effect=AssertionError('Must refuse before actual control')):
                with self.assertRaisesRegex(ValueError, 'independent'):
                    worker.preflight('CPU peer fixture')


if __name__ == '__main__':
    unittest.main()
