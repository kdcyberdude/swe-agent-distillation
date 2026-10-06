"""Six CPU checks; real captured operand payloads and CUDA are never read/run."""
import copy
import inspect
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
from transformers import Gemma4TextConfig
import actual_MLP_dense_cache_BCB_component_v1 as c
import launch_actual_MLP_dense_cache_BCB_parent_v1 as p
import qat_actor_native_marlin_linear_v4 as native
import qat_native_marlin_shared_host_dense_vjp_v1 as baseline
import qat_native_marlin_shared_host_mlp_dense_cache_v1 as candidate
from qat_actor_aligned_gelu_mlp_v1 import actor_aligned_gelu_forward
from qat_bf16_reduction_scope_v1 import full_precision_bf16_reduction
from qat_recomputed_mlp_policy_v1 import RecomputedMLP


def tiny():
    config = Gemma4TextConfig(hidden_size=4, intermediate_size=8, num_hidden_layers=60,
        num_kv_shared_layers=0, use_double_wide_mlp=False, hidden_activation='gelu_pytorch_tanh')
    generator = torch.Generator().manual_seed(11)
    dense = {name: (torch.randn(shape, generator=generator) / 8).to(torch.bfloat16)
        for name, shape in (('gate_proj', (8, 4)), ('up_proj', (8, 4)), ('down_proj', (4, 8)))}
    specs = {}
    for name, weight in dense.items():
        prefix = 'model.language_model.layers.5.mlp.'
        specs[name] = {'stem': prefix + name, 'shape': tuple(weight.shape), 'layer': 5,
            'path': 'CPU_fixture_only', 'checkpoint_stat': (1, 2, 3, 4),
            'group_stems': (prefix + name,), 'group_shape': tuple(weight.shape),
            'output_slice': (0, weight.shape[0])}
    return config, dense, specs


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())
        native.clear_native_marlin_caches()

    def test_actual_receipt_geometry_and_original_wrapper_without_payload(self):
        digest = c.shared.digest
        def metadata_only(path):
            self.assertNotEqual(Path(path).suffix, '.bf16')
            self.assertNotEqual(Path(path).name, 'model.safetensors')
            return digest(path)
        with patch.object(c.shared, 'digest', side_effect=metadata_only):
            manifest, receipt = c.preflight(c.CONFIG)
        self.assertEqual(receipt['total_bytes'], 693633024)
        self.assertEqual(manifest['resource_request']['physical_gpu_indices'], [5])
        self.assertEqual(c.ORDER, ('baseline_before', 'candidate', 'baseline_after'))
        config, dense, specs = tiny()
        module = c.build_mlp(config, dense, specs, baseline.SharedHostDenseNativeMarlinVJP, lambda _: None)
        self.assertIs(type(module), RecomputedMLP)
        self.assertIs(module._original_forward, actor_aligned_gelu_forward)
        self.assertIs(module.forward.__func__, RecomputedMLP.forward)
        for name in dense:
            self.assertEqual(getattr(module, name).forward.__func__.__code__, native._native_linear_forward.__code__)
            self.assertIs(getattr(module, name).weight.untyped_storage(), dense[name].untyped_storage())
        self.assertIs(c.run.__code__, c.ownership.control.run.__code__)

    def test_wrong_receipt_geometry_resources_and_argv_refused(self):
        good = c.shared.read_json(c.CONFIG)
        cases = []
        for section, key, value in (('component_contract', 'length', 2053),
                ('resource_request', 'physical_gpu_indices', [0]),
                ('actual_dense_inputs', 'sha256', '0' * 64)):
            bad = copy.deepcopy(good); bad[section][key] = value; cases.append(bad)
        bad = copy.deepcopy(good); bad['command'][-3] = 'old_worker.py'; cases.append(bad)
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            path = Path(directory) / 'fixture.json'
            for row in cases:
                path.write_text(json.dumps(row))
                with self.assertRaises(RuntimeError): c.preflight(path)

    def test_tiny_original_MLP_full_inputVJP_cache_and_repeat_bytes(self):
        config, dense, specs = tiny(); by_stem = {specs[name]['stem']: weight for name, weight in dense.items()}
        generator = torch.Generator().manual_seed(13)
        inputs = (torch.randn((1, 8767, 4), generator=generator) / 8).to(torch.bfloat16)
        dy = (torch.randn((1, 8767, 4), generator=generator) / 16).to(torch.bfloat16)
        cache = candidate.MLPDenseCache('a' * 64); saved = []
        # Tiny CPU-only native-forward substitute; the production callback is unchanged.
        def fixture_forward(x, spec, _provider):
            return torch.nn.functional.linear(x, by_stem[spec['stem']])
        with patch.dict(baseline._scope, shared_native_forward=fixture_forward), full_precision_bf16_reduction():
            for vjp in (baseline.SharedHostDenseNativeMarlinVJP,
                    candidate.make_mlp_cached_native_vjp(cache), baseline.SharedHostDenseNativeMarlinVJP):
                module = c.build_mlp(config, dense, specs, vjp, lambda _: None)
                x = inputs.clone().requires_grad_()
                with torch.autograd.graph.save_on_cpu(pin_memory=False): value = module(x)
                value.backward(dy)
                saved.append((value.detach(), x.grad))
        self.assertEqual(cache.readout()['copy_calls'], 3)
        self.assertEqual(cache.readout()['hits'], 24)
        for result in saved[1:]:
            for before, after in zip(saved[0], result):
                self.assertTrue(c.byte_compare(before, after)['raw_bytes_exact'])
        cache.clear(); self.assertTrue(cache.empty())

    def test_effective_phase_cleanup_on_failure_and_late_peak(self):
        _, dense, specs = tiny(); cache = candidate.MLPDenseCache('b' * 64)
        cache.stage(dense['gate_proj'], specs['gate_proj'], torch.device('cpu'))
        with patch.object(c, 'measured', side_effect=RuntimeError('CPU injected phase failure')):
            with self.assertRaisesRegex(RuntimeError, 'injected phase failure'):
                c.measured_phase(None, None, None, None, cache)
        self.assertTrue(cache.empty())
        with patch.object(c, 'measured', return_value=({}, {'peak_allocated_bytes': 1, 'peak_reserved_bytes': 4 * 2**30 + 1})):
            with self.assertRaisesRegex(RuntimeError, 'peak exceeded'):
                c.measured_phase(None, None, None, None, cache)
        self.assertTrue(cache.empty())

    def test_readonly_tiny_mapping_and_immutable_byte_change_refusal(self):
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            path = Path(directory) / 'CPU_fixture.bf16'
            tensor = torch.arange(8).to(torch.bfloat16).reshape(2, 4)
            path.write_bytes(tensor.view(torch.uint8).numpy().tobytes())
            receipt = {'copied_operands': {'text_model.layers.5.mlp.gate_proj.weight': {
                'path': str(path), 'sha256': c.shared.digest(path), 'bytes': 16, 'descriptor': {'shape': [2, 4]}}}}
            with c.mapped_dense(receipt) as rows:
                self.assertEqual(c.shared.tensor_sha(rows['gate_proj']), c.shared.tensor_sha(tensor))
                self.assertEqual(rows['gate_proj'].device.type, 'cpu')
            path.write_bytes(b'\0' * 16)
            with self.assertRaisesRegex(RuntimeError, 'bytes changed'):
                with c.mapped_dense(receipt): self.fail('Must refuse before returning changed bytes')

    def test_effective_parent_review_and_preCUDA_owner_refusal(self):
        self.assertIs(p.main.__globals__['build'], p.build)
        self.assertIs(p.main.__globals__['review_gate'], p.review_gate)
        self.assertIs(p.build.__globals__['probe'], c)
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            packet = Path(directory) / 'packet.json'; peer = Path(directory) / 'peer.json'
            packet.write_text(json.dumps({'source_sha256': {'CPU_fixture': 'a' * 64}}))
            row = {'kind': 'actual_MLP_dense_cache_BCB_v1_independent_source_review', 'status': 'pass_CPU_source_scope_only',
                'independent_review': True, 'source_sha256': {'CPU_fixture': 'a' * 64},
                'reviewed_packet': {'path': str(packet), 'sha256': p.p.sha(packet)}}
            gate = FunctionType(p.review_gate.__code__, {**p.review_gate.__globals__, 'PACKET': packet})
            peer.write_text(json.dumps(row)); gate({'path': str(peer), 'sha256': p.p.sha(peer)})
            peer.write_text(json.dumps({**row, 'independent_review': False}))
            with self.assertRaises(RuntimeError): gate({'path': str(peer), 'sha256': p.p.sha(peer)})
        gate = FunctionType(c.execution_gate.__code__, {**c.execution_gate.__globals__, 'preflight': lambda _: ({}, None)})
        with patch.dict(os.environ, QAT_LAB_GPU_LEASE='1', CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='0', WORLD_SIZE='1'):
            with self.assertRaisesRegex(RuntimeError, 'Root-owned exact GPU lease'): gate(c.OUT / 'manifest.json')


if __name__ == '__main__': unittest.main()
