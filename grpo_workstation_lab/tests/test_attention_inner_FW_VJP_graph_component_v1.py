"""Four CPU owner/timer/byte/dry checks; no graph capture or GPU operands."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import attention_inner_FW_VJP_graph_component_v1 as c
import launch_attention_inner_FW_VJP_graph_component_parent_v1 as p
from qat_bf16_reduction_scope_v1 import full_precision_bf16_reduction


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())
    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def test_real_preflight_exact_tail_scope_and_wrong_fields(self):
        manifest, _ = c.preflight(c.CONFIG)
        self.assertEqual(c.CONTRACT['Q'], [1, 4, 575, 512]); self.assertEqual(c.CONTRACT['KV'], [1, 1, 8767, 512])
        self.assertEqual(c.CONTRACT['scaling'], 1.0); self.assertEqual(c.CONTRACT['different_value_replays'], 1)
        source = (c.ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py').read_text()
        self.assertIn('self.scaling = 1.0', source[source.index('class Gemma4TextAttention'):source.index('class Gemma4TextAttention') + 2500])
        variants = []
        for section, key, value in (('component_contract', 'q_start', 0),
                ('component_contract', 'scaling', 512**-.5), ('resource_request', 'ports', [29812])):
            wrong = copy.deepcopy(manifest); wrong[section][key] = value; variants.append(wrong)
        wrong = copy.deepcopy(manifest); wrong['command'][-3] = 'old_driver.py'; variants.append(wrong)
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            path = Path(directory) / 'config.json'
            for wrong in variants:
                path.write_text(json.dumps(wrong))
                with self.assertRaises(RuntimeError): c.preflight(path)

    def test_actual_owner_header_precedes_every_graph_or_CUDA_call(self):
        gate = FunctionType(c.execution_gate.__code__, {**c.execution_gate.__globals__, 'preflight': lambda _: ({}, None)})
        with patch.dict(c.run_component.__globals__, execution_gate=gate), \
                patch.dict(os.environ, QAT_LAB_GPU_LEASE='1', CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='0', WORLD_SIZE='1'), \
                patch.object(torch.cuda, 'device_count', side_effect=AssertionError('No CUDA before owner')), \
                patch.object(c.backend, 'SingleInnerGraph', side_effect=AssertionError('No graph before owner')):
            with self.assertRaisesRegex(RuntimeError, 'Root-owned exact GPU lease'): c.run_component(c.OUT / 'manifest.json')
        self.assertIs(c.execution_gate.__globals__['preflight'], c.preflight)
        self.assertIs(c.run.__globals__['_run'], c.run_component)

    def test_raw_full_vjp_stale_lifetime_failure_and_measured_API_timer(self):
        source = {name: torch.ones(2, 2, dtype=torch.bfloat16 if name in ('forward', 'dQ') else torch.float32) for name in c.LABELS}
        first = {name: value.clone() for name, value in source.items()}
        other = {name: value * 2 for name, value in source.items()}
        self.assertTrue(c.passed(c.checks(source, first)))
        self.assertFalse(c.passed(c.checks(other, first)))  # Reject stale replay.
        self.assertTrue(c.passed(c.checks(source, first)))  # Retained fresh result unchanged.
        bad = dict(first); bad.pop('dK')
        with self.assertRaisesRegex(RuntimeError, 'All three'): c.checks(source, bad)
        engine = SimpleNamespace(run=lambda *args: tuple(source.values()))
        with full_precision_bf16_reduction(), patch.object(torch, 'are_deterministic_algorithms_enabled', return_value=True), \
                patch.object(torch, 'is_deterministic_algorithms_warn_only_enabled', return_value=False), \
                patch.object(torch.cuda, 'synchronize'), patch.object(torch.cuda, 'reset_peak_memory_stats'), \
                patch.object(torch.cuda, 'max_memory_allocated', return_value=100), \
                patch.object(torch.cuda, 'max_memory_reserved', return_value=200), \
                patch.dict(c.measured.__globals__, memory_snapshot=lambda: {'CPU_fixture': True}), \
                patch.object(c.time, 'monotonic', side_effect=[10., 12., 20., 24.]):
            values, timing = c.measured(engine, (1, 2, 3, 4), torch.device('cpu'))
            self.assertEqual(timing['seconds'], 2.); self.assertIn('copies/replay/fresh', timing['scope'])
            with patch.object(torch.cuda, 'max_memory_reserved', return_value=4 * 2**30 + 1):
                with self.assertRaisesRegex(RuntimeError, 'GPU4GiB cap'): c.measured(engine, (1, 2, 3, 4), torch.device('cpu'))

    def test_actual_default_parent_dry_and_exact_review_gate(self):
        config = p.controls.load(p.CONFIG)
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            packet = Path(directory) / 'packet.json'; review = Path(directory) / 'review.json'
            packet.write_text(json.dumps({'CPU_tests_passed': 4, 'CUDA_initialized': False,
                'kind': 'attention_inner_FW_VJP_graph_component_v1_CPU_candidate', 'config_sha256': p.p.sha(p.CONFIG),
                'execution_source_sha256': config['source_sha256'], 'source_sha256': config['source_sha256']}))
            output = io.StringIO()
            with patch.dict(p.main.__globals__, PACKET=packet, live_preflight=lambda _: self.fail('No live preflight in dry')), \
                    patch.object(sys, 'argv', ['CPU_dry']), contextlib.redirect_stdout(output): p.main()
            result = json.loads(output.getvalue()); self.assertTrue(result['CPU_dry_only'])
            self.assertEqual(result['resource_request']['ports'], [29814]); self.assertEqual(result['id'], c.IDENT)
            gate = FunctionType(p.review_gate.__code__, {**p.review_gate.__globals__, 'PACKET': packet})
            row = {'kind': 'attention_inner_FW_VJP_graph_component_v1_independent_source_review',
                'status': 'pass_CPU_source_scope_only', 'independent_review': True,
                'source_sha256': config['source_sha256'], 'reviewed_packet': {'path': str(packet), 'sha256': p.p.sha(packet)}}
            review.write_text(json.dumps(row)); gate({'path': str(review), 'sha256': p.p.sha(review)})
            review.write_text(json.dumps({**row, 'independent_review': False}))
            with self.assertRaises(RuntimeError): gate({'path': str(review), 'sha256': p.p.sha(review)})
        self.assertIs(p.build.__globals__['probe'], c)
        self.assertIs(p.main.__globals__['build'], p.build)

if __name__ == '__main__': unittest.main()
