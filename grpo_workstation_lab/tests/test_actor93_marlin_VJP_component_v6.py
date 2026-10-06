import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import actor93_marlin_VJP_component_v6 as candidate
import qat_actor_native_marlin_linear_v4 as native


class DifferentiableComponentCPUChecks(unittest.TestCase):
    def test_actual_source_baseline_and_differentiable_scope_gates(self):
        manifest = json.loads((candidate.LAB / 'reports/actor93_marlin_VJP_component_v6_root_template.json').read_text())['manifest']
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'manifest.json'; path.write_text(json.dumps(manifest))
            candidate.preflight(path)
            for field, value in [('fixed_dense_weight_input_VJP', False), ('checkpointed_component_rows', 16384),
                                 ('use_fp32_reduce', False), ('policy_numerical_qualified', True)]:
                changed = copy.deepcopy(manifest); changed['component_contract'][field] = value
                path.write_text(json.dumps(changed))
                with self.assertRaises(RuntimeError): candidate.preflight(path)
        self.assertEqual(candidate.CONTRACT['native_backward_passes'], 34)
        self.assertEqual(candidate.CONTRACT['backward_passes'], 68)
        self.assertEqual(candidate.CONTRACT['optimizer_steps'], 0)
        self.assertFalse(torch.cuda.is_initialized())

    def test_real32768_tensor_checkpointed_chunks_match_dense_input_derivative(self):
        native.clear_native_marlin_caches()
        for layer in (0, 1, 0):
            native._current_layer(0, layer)
            prepared = (torch.ones(8, dtype=torch.uint8),)
            native._CPU_CACHE[(layer,)] = prepared
            native._METRICS['CPU_prepared_bytes'] = 8
            native._cache_current_layer(0, layer, (layer,), prepared)
            self.assertEqual(len(native._CPU_CACHE), 1)
            self.assertEqual(native.cache_readout()['GPU_active_layers'], {'0': layer})
        self.assertEqual(native.cache_readout()['CPU_layer_evictions'], 2)
        self.assertEqual(native.cache_readout()['GPU_layer_transitions'], 2)
        self.assertEqual(native.CPU_LIMIT_BYTES, 306561024)
        native.clear_native_marlin_caches()
        generator = torch.Generator().manual_seed(2)
        weight = torch.randn(7, 5, generator=generator).to(torch.bfloat16)
        x = torch.randn(1, 32768, 5, generator=generator).to(torch.bfloat16).requires_grad_()
        go = torch.randn(1, 1024, 7, generator=generator).to(torch.bfloat16)
        flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        try:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            with patch.object(native, '_native_forward', side_effect=lambda inputs, spec: F.linear(inputs, weight)):
                for index in range(32):
                    part = x[:, index * 1024:(index + 1) * 1024]
                    actual = checkpoint(lambda value: native.native_marlin_fixed_base(value, weight, {'shape': (7, 5)}),
                        part, use_reentrant=False, preserve_rng_state=False)
                    ref = part.detach().clone().requires_grad_(); F.linear(ref, weight).backward(go)
                    actual.backward(go)
                    self.assertTrue(torch.equal(x.grad[:, index * 1024:(index + 1) * 1024], ref.grad))
            self.assertTrue(torch.isfinite(x.grad).all()); self.assertGreater(x.grad.float().abs().sum().item(), 0)
            self.assertIsNone(weight.grad)
            self.assertEqual(native.cache_readout()['GPU_projection_entries'], 0)
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = flag
        self.assertNotIn('vllm', sys.modules)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
