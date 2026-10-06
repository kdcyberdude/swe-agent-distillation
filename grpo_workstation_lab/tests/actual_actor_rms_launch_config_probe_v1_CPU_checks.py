"""Bounded real-row/source/config binding checks without CUDA or compilation."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import unittest

import torch
import actual_actor_rms_launch_config_probe_v1 as probe


class FocusedCPUChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((probe.ROOT / 'grpo_workstation_lab/reports/'
            'actual_actor_rms_launch_config_probe_v1_manifest_template.json').read_text())

    def test_both_actual_source_bodies_and_all_pins(self):
        probe.preflight(self.manifest)
        for relative, digest in self.manifest['source_sha256'].items():
            self.assertEqual(probe.sha(probe.ROOT / relative), digest, relative)
        self.assertFalse(torch.cuda.is_initialized())

    def test_exact_two_actual_serialized_configs(self):
        proof = json.loads((probe.ROOT / 'grpo_workstation_lab/reports/'
            'matched_cast_actual93_numerical_cause_focused_independent_review_v2.json').read_text())
        for spec, key in zip(probe.CONFIGS, ('QATSERVICEV93', 'POSTUPDATEBASE16DIAGV1')):
            actual = proof['compiled_same_source_different_bound_launch'][key]['config']
            self.assertEqual({k: v for k, v in spec.items() if k != 'label'},
                {**actual['kwargs'], 'num_warps': actual['num_warps'],
                    'num_stages': actual['num_stages'], 'num_ctas': actual['num_ctas']})
        tampered = deepcopy(self.manifest)
        tampered['kernel_configs'][1]['R0_BLOCK'] = 256
        with self.assertRaises(ValueError):
            probe.preflight(tampered)

    def test_real_current_hidden_stress_scope_and_tamper(self):
        for item in self.manifest['hidden_inputs']:
            packed = probe.load_stress_input(item)
            actual = torch.load(probe.ROOT / item['hidden'], map_location='cpu', weights_only=True)['hidden_row']
            self.assertEqual(packed.shape, (1, 16384))
            self.assertEqual(packed.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(packed.reshape(64, 256)[:21], actual.reshape(21, 256)))
            self.assertTrue(torch.equal(packed.reshape(64, 256)[21:42], actual.reshape(21, 256)))
            self.assertTrue(torch.isfinite(packed).all())
        for field in ('input_scope', 'hidden_sha256', 'prefix_ids_sha256'):
            tampered = deepcopy(self.manifest)
            if field == 'input_scope':
                tampered[field] = 'actual_actor_QKV_preinput'
            else:
                tampered['hidden_inputs'][0][field] = '0' * 64
            with self.assertRaises(ValueError):
                probe.preflight(tampered)

    def test_runtime_gate_rejects_missing_root_lease_before_live_actions(self):
        with self.assertRaises(RuntimeError):
            probe.gate()
        tampered = deepcopy(self.manifest)
        tampered['resource_request']['host_ram_peak_gib_estimate'] = 64
        with self.assertRaises(ValueError):
            probe.preflight(tampered)
        self.assertFalse(torch.cuda.is_initialized())

    def test_direct_JIT_options_match_installed_backend_and_inductor_mapping(self):
        site = probe.ROOT / 'benchmarks/.venv/lib/python3.12/site-packages'
        tree = ast.parse((site / 'triton/backends/nvidia/compiler.py').read_text())
        options = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'CUDAOptions')
        fields = {node.target.id for node in options.body if isinstance(node, ast.AnnAssign)}
        self.assertTrue(set(self.manifest['compiler_options']) <= fields)
        self.assertNotIn('disable_ftz', fields)
        self.assertIn('if compile_meta.get("disable_ftz", False):\n                options["enable_reflect_ftz"] = False',
            (site / 'torch/_inductor/runtime/triton_heuristics.py').read_text())
        self.assertEqual(self.manifest['compiler_options']['enable_reflect_ftz'], True)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main(verbosity=2)
