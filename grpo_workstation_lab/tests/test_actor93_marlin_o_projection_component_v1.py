import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import actor93_marlin_o_projection_component_v1 as candidate


class FrozenComponentCPUChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((candidate.LAB / 'reports/actor93_marlin_o_projection_component_v1_root_template.json').read_text())['manifest']

    def preflight(self, manifest):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'manifest.json'
            path.write_text(json.dumps(manifest))
            return candidate.preflight(path)

    def test_actual_saved_row_and_real_checkpoint_component_match(self):
        manifest, reference = self.preflight(self.manifest)
        packed, dense = candidate.load_component(reference)
        self.assertEqual(tuple(dense.shape), (5376, 8192))
        self.assertEqual(dense.dtype, torch.bfloat16)
        self.assertFalse(dense.requires_grad)
        self.assertTrue(torch.isfinite(dense).all())
        row = torch.load(candidate.ROOT / manifest['row_artifact'], map_location='cpu', weights_only=True)['reconstructed_input_row0']
        self.assertEqual(tuple(row.shape), (1, 1, 8192))
        self.assertEqual(row.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(row).all())
        self.assertEqual(tuple(packed['weight_packed'].t().shape), (1024, 5376))
        self.assertEqual(tuple(packed['weight_scale'].t().shape), (256, 5376))
        self.assertFalse(torch.cuda.is_initialized())

    def test_source_precision_layout_and_resource_faults_fail_before_cuda(self):
        for field, value in [('use_fp32_reduce', False), ('use_atomic_add', True),
                             ('group_size', 64), ('policy_numerical_qualified', True)]:
            changed = copy.deepcopy(self.manifest)
            changed['component_contract'][field] = value
            with self.assertRaises(RuntimeError): self.preflight(changed)
        changed = copy.deepcopy(self.manifest); changed['resource_request']['physical_gpu_indices'] = [0, 1, 5]
        with self.assertRaises(RuntimeError): self.preflight(changed)
        changed = copy.deepcopy(self.manifest)
        key = next(iter(changed['source_sha256'])); changed['source_sha256'][key] = '0' * 64
        with self.assertRaises(RuntimeError): self.preflight(changed)
        changed = copy.deepcopy(self.manifest); changed['base_sha256'] = '0' * 64
        with self.assertRaises(RuntimeError): self.preflight(changed)
        self.assertFalse(torch.cuda.is_initialized())

    def test_complete_output_comparison_and_scope(self):
        a = torch.tensor([1., 2., 3.], dtype=torch.bfloat16)
        b = torch.tensor([1., 2.25, 3.], dtype=torch.bfloat16)
        self.assertEqual(candidate.compare(a, a), {'exact_equal': True, 'changed_values': 0, 'max_abs': 0., 'mean_abs': 0.})
        self.assertEqual(candidate.compare(a, b)['changed_values'], 1)
        with self.assertRaises(RuntimeError): candidate.compare(a, a * float('nan'))
        self.assertEqual(candidate.CONTRACT['backward_passes'], 0)
        self.assertEqual(candidate.CONTRACT['optimizer_steps'], 0)
        self.assertFalse(candidate.CONTRACT['policy_numerical_qualified'])
        self.assertIn('no captured actor input', candidate.CONTRACT['input_scope'])
        self.assertNotIn('vllm', sys.modules)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
