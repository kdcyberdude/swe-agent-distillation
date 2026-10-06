"""Six bounded CPU geometry/admission/byte/memory checks; no GPU computation."""
import ast
import copy
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G / 'adapters'), str(G / 'orchestration')]
import torch
import kv_accumulator8767_BCB_component_v1 as c
import launch_kv_accumulator8767_BCB_parent_v1 as p
import gemma_kv_accumulator_attention_v1 as candidate


class ComponentCPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_frozen_geometry_order_and_unchanged_math(self):
        manifest, _ = c.preflight(c.CONFIG)
        self.assertEqual(c.ORDER, ('baseline_before', 'candidate', 'baseline_after'))
        self.assertEqual(c.CASE, {'rank': 0, 'layer_type': 'full_attention', 'length': 8767,
            'query_heads': 32, 'kv_heads': 4, 'dimension': 512, 'window': None})
        self.assertEqual(manifest['resource_request']['physical_gpu_indices'], [5])
        self.assertIs(c.measured, c.control.measured)
        self.assertIs(c.run.__code__, c.control.run.__code__)
        self.assertIs(c.run.__globals__['_run'], c.run_component)
        self.assertIs(candidate._KVAccumulatedBackward.forward, candidate.previous._ReleasedInputsBackward.forward)
        self.assertEqual(c.previous.addition_order(c.CASE, True), c.previous.addition_order(c.CASE, False))
        traffic = c.previous.transfer_model(c.CASE)
        self.assertEqual(traffic['largest_accumulator_bytes'], 35909632)
        self.assertEqual(traffic['candidate_expected_KV_D2H_bytes'], 143638528)
        with patch.object(torch.cuda, 'mem_get_info', return_value=(35909632 + 512 * 2**20 - 1, 32 * 2**30)):
            self.assertFalse(candidate.can_accumulate(torch.device('cuda:0'), 35909632))
        tree = ast.parse(inspect.getsource(c.run_component))
        self.assertIn('zip(ORDER, (baseline, candidate, baseline))', ast.unparse(tree))

    def test_wrong_shape_order_GPU_receipt_and_argv_refuse(self):
        good = c.shared.read_json(c.CONFIG)
        with tempfile.TemporaryDirectory(dir=G / 'reports') as directory:
            path = Path(directory) / 'fixture.json'
            cases = []
            for field, value in (('length', 2053), ('dimension', 256)):
                bad = copy.deepcopy(good); bad['component_contract']['cases'][0][field] = value; cases.append(bad)
            bad = copy.deepcopy(good); bad['component_contract']['measured_order'].reverse(); cases.append(bad)
            bad = copy.deepcopy(good); bad['resource_request']['physical_gpu_indices'] = [0]; cases.append(bad)
            bad = copy.deepcopy(good); bad['model_identity_receipt'] = str(c.control.CONFIG.relative_to(c.ROOT)); cases.append(bad)
            bad = copy.deepcopy(good); bad['command'][-3] = 'old_worker.py'; cases.append(bad)
            for bad in cases:
                path.write_text(json.dumps(bad))
                with self.assertRaises(RuntimeError): c.preflight(path)

    def test_signed_zero_raw_bytes_and_nonfinite_refusal(self):
        before = torch.tensor([0.], dtype=torch.bfloat16)
        after = torch.tensor([-0.], dtype=torch.bfloat16)
        row = c.byte_compare(before, after)
        self.assertTrue(row['exact_equal']); self.assertFalse(row['raw_bytes_exact'])
        self.assertTrue(c.byte_compare(before, before.clone())['raw_bytes_exact'])
        with self.assertRaises(RuntimeError): c.byte_compare(before, torch.tensor([float('nan')], dtype=torch.bfloat16))

    def test_real_gate_rejects_wrong_GPU_environment_before_owner_or_CUDA(self):
        good = c.shared.read_json(c.CONFIG)
        gate = FunctionType(c.execution_gate.__code__, {**c.execution_gate.__globals__, 'preflight': lambda _: (good, None)})
        with patch.dict(os.environ, QAT_LAB_GPU_LEASE='1', CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID', WORLD_SIZE='1'), \
                patch.object(torch.cuda, 'set_device', side_effect=AssertionError('CUDA must not be reached')):
            with self.assertRaisesRegex(RuntimeError, 'Root-owned exact GPU lease'):
                gate(c.OUT / 'manifest.json')
        original = c.shared.execution_gate.__code__
        self.assertEqual(c.execution_gate.__code__.co_code, original.co_code)
        self.assertEqual(c.execution_gate.__code__.co_consts, tuple({'0,1,5': '5', '3': '1'}.get(value, value)
            if isinstance(value, str) else value for value in original.co_consts))

    def test_whole_owner_memory_refuses_late_peak_max_and_cgroup(self):
        owner = {'control_group': '/CPU_fixture_only'}
        row = {'cgroup': '/sys/fs/cgroup/CPU_fixture_only', 'current_bytes': 1, 'peak_bytes': 8 * 2**30, 'max_bytes': 8 * 2**30}
        c.require_memory(row, owner)
        for key, value in (('peak_bytes', 8 * 2**30 + 1), ('max_bytes', 9 * 2**30), ('cgroup', '/different')):
            with self.assertRaises(RuntimeError): c.require_memory({**row, key: value}, owner)

    def test_parent_review_refuses_wrong_binding_and_live_resources_not_called(self):
        with tempfile.TemporaryDirectory(dir=G / 'reports') as directory:
            root = Path(directory); packet = root / 'CPU_fixture_packet.json'; peer = root / 'CPU_fixture_review.json'
            source = {'CPU_fixture_only': '0' * 64}
            packet.write_text(json.dumps({'source_sha256': source}))
            valid = {'kind': 'kv_accumulator8767_BCB_v1_independent_source_review', 'status': 'pass_CPU_source_scope_only',
                'independent_review': True, 'source_sha256': source,
                'reviewed_packet': {'path': str(packet), 'sha256': p.p.sha(packet)}}
            with patch.object(p, 'PACKET', packet), patch.object(p, 'live_preflight', side_effect=AssertionError('No runtime')):
                peer.write_text(json.dumps(valid)); p.review_gate({'path': str(peer), 'sha256': p.p.sha(peer)})
                for key, value in (('kind', 'old2053_review'), ('independent_review', False), ('source_sha256', {})):
                    peer.write_text(json.dumps({**valid, key: value}))
                    with self.assertRaises(RuntimeError): p.review_gate({'path': str(peer), 'sha256': p.p.sha(peer)})
                with self.assertRaises(RuntimeError): p.review_gate({'path': str(peer), 'sha256': 'f' * 64})


if __name__ == '__main__': unittest.main()
