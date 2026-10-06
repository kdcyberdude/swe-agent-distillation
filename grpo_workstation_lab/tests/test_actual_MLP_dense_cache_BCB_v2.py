"""Four tiny mapping-owner regressions; no captured tensors or CUDA."""
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import actual_MLP_dense_cache_BCB_component_v1 as old
import actual_MLP_dense_cache_BCB_component_v2 as c
import launch_actual_MLP_dense_cache_BCB_parent_v2 as parent


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())
        self.directory = tempfile.TemporaryDirectory(dir=LAB / 'reports')
        self.path = Path(self.directory.name) / 'CPU_tiny.bf16'
        self.data = torch.arange(8).to(torch.bfloat16).reshape(2, 4)
        self.path.write_bytes(self.data.view(torch.uint8).numpy().tobytes())
        self.receipt = {'copied_operands': {'text_model.layers.5.mlp.gate_proj.weight': {
            'path': str(self.path), 'sha256': c.shared.digest(self.path), 'bytes': 16,
            'descriptor': {'shape': [2, 4]}}}}
        self.mappings = []; self.original_mmap = c.mmap.mmap

    def record(self, *args, **kwargs):
        result = self.original_mmap(*args, **kwargs); self.mappings.append(result); return result

    def tearDown(self):
        self.directory.cleanup()
        self.assertFalse(torch.cuda.is_initialized())

    def test_normal_and_released_parameter_close(self):
        with patch.object(c.mmap, 'mmap', side_effect=self.record):
            with c.mapped_dense(self.receipt) as rows:
                parameter = torch.nn.Parameter(rows['gate_proj'], requires_grad=False)
                self.assertEqual(c.shared.tensor_sha(parameter), self.receipt['copied_operands']['text_model.layers.5.mlp.gate_proj.weight']['sha256'])
                del parameter
        self.assertTrue(self.mappings[0].closed)

    def test_borrowed_tensor_and_Parameter_keep_actual_mapping_alive(self):
        for use_parameter in (False, True):
            with patch.object(c.mmap, 'mmap', side_effect=self.record):
                with self.assertRaisesRegex(RuntimeError, 'refuse unmap'):
                    with c.mapped_dense(self.receipt) as rows:
                        borrowed = rows['gate_proj']
                        if use_parameter: borrowed = torch.nn.Parameter(borrowed, requires_grad=False)
            mapping = self.mappings[-1]
            self.assertFalse(mapping.closed)
            self.assertEqual(c.shared.tensor_sha(borrowed), c.shared.tensor_sha(self.data))
            with self.assertRaises(BufferError): mapping.close()
            del borrowed; gc.collect(); mapping.close()

    def test_saved_context_and_failed_phase_cannot_unmap(self):
        class Saved(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, weight): ctx.save_for_backward(weight); return x * 2
            @staticmethod
            def backward(ctx, dy):
                (weight,) = ctx.saved_tensors
                return dy * weight[0, 0], None
        with patch.object(c.mmap, 'mmap', side_effect=self.record):
            with self.assertRaisesRegex(RuntimeError, 'refuse unmap'):
                with c.mapped_dense(self.receipt) as rows:
                    x = torch.ones(1, requires_grad=True); value = Saved.apply(x, rows['gate_proj'])
        self.assertFalse(self.mappings[-1].closed)
        value.backward(); del value; gc.collect(); self.mappings[-1].close()
        with patch.object(c.mmap, 'mmap', side_effect=self.record):
            with self.assertRaisesRegex(RuntimeError, 'refuse unmap') as error:
                with c.mapped_dense(self.receipt) as rows:
                    borrowed = rows['gate_proj']
                    raise RuntimeError('Preserved tiny phase failure')
        self.assertIn('Preserved tiny phase failure', str(error.exception.__context__))
        self.assertFalse(self.mappings[-1].closed)
        del borrowed; gc.collect(); self.mappings[-1].close()

    def test_effective_V2_namespaces_and_original_math_source(self):
        manifest, receipt = c.preflight(c.CONFIG)
        self.assertEqual(manifest['command'][-3], str(Path(c.__file__).resolve()))
        self.assertIs(c.run_component.__globals__['mapped_dense'], c.mapped_dense)
        self.assertIs(c.execution_gate.__globals__['preflight'], c.preflight)
        self.assertIs(c.run.__globals__['_run'], c.run_component)
        self.assertIs(c.run_component.__code__, old.run_component.__code__)
        self.assertIs(c.build_mlp.__code__, old.build_mlp.__code__)
        self.assertIs(parent.main.__globals__['build'], parent.build)
        self.assertIs(parent.build.__globals__['probe'], c)
        self.assertIn('actual_MLP_dense_cache_BCB_v2_CPU_candidate', parent.build.__code__.co_consts)
        self.assertIn('actual_MLP_dense_cache_BCB_v2_independent_source_review', parent.review_gate.__code__.co_consts)
        self.assertEqual(receipt['total_bytes'], 693633024)


if __name__ == '__main__': unittest.main()
