import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import actor93_marlin_geometry_component_v3 as candidate
import qat_bf16_recomputed_policy_v19 as factory


class GeometryComponentCPUChecks(unittest.TestCase):
    def test_frozen_actual_meta_fused_specs_and_stress_input(self):
        template = json.loads((candidate.LAB / 'reports/actor93_marlin_geometry_component_v3_root_template.json').read_text())
        policy = factory.make_policy(candidate.BASE)
        expected = json.loads(json.dumps(candidate.specs_from_policy(policy)))
        self.assertEqual(template['manifest']['fused_specs'], expected)
        source = torch.load(candidate.ROOT / template['manifest']['row_artifact'], map_location='cpu', weights_only=True)
        self.assertEqual(tuple(source['reconstructed_input_row0'].shape), (1, 1, 8192))
        self.assertEqual(tuple(source['output_rows']['full_reduction_false'].shape), (5376,))
        self.assertEqual(candidate.COUNTS, (1, 2, 8, 1024, 2048, 12109))
        self.assertEqual(len(expected), 8)
        self.assertEqual(expected['5.qkv']['group_stems'][1], expected['5.qkv']['group_stems'][2])
        self.assertTrue(all(spec['output_slice'] == [0, spec['group_shape'][0]] for spec in expected.values()))
        self.assertFalse(torch.cuda.is_initialized())

    def test_source_contract_and_execution_gates_reject_wrong_scope(self):
        manifest = json.loads((candidate.LAB / 'reports/actor93_marlin_geometry_component_v3_root_template.json').read_text())['manifest']
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'manifest.json'; path.write_text(json.dumps(manifest))
            candidate.preflight(path)
            with self.assertRaisesRegex(RuntimeError, 'output root'): candidate.execution_gate(path)
            for field, value in [('generated_M', 8), ('geometry_component_rows', 16384),
                    ('physical_actor_geometry_proved', True), ('use_fp32_reduce', False)]:
                changed = copy.deepcopy(manifest); changed['component_contract'][field] = value
                path.write_text(json.dumps(changed))
                with self.assertRaises(RuntimeError): candidate.preflight(path)
            changed = copy.deepcopy(manifest); changed['fused_specs']['5.qkv']['group_stems'][2] = 'unknown'
            path.write_text(json.dumps(changed))
            with self.assertRaises((RuntimeError, KeyError)): candidate.preflight(path)
        self.assertEqual(candidate.CONTRACT['optimizer_steps'], 0)
        self.assertFalse(candidate.CONTRACT['full_model_loaded'])
        self.assertFalse(candidate.CONTRACT['physical_actor_geometry_proved'])
        self.assertNotIn('vllm', sys.modules)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
