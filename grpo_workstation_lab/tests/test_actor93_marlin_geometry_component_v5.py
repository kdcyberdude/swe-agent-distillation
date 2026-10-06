import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import actor93_marlin_geometry_component_v5 as candidate
import qat_bf16_recomputed_policy_v19 as factory
import qat_actor_native_marlin_linear_v1 as native


class GeometryComponentCPUChecks(unittest.TestCase):
    def test_reference_selects_prompt_and_M8_padded_decode(self):
        inputs=torch.zeros(1,16,2);row=inputs[:,:1]
        prompt=torch.arange(16).reshape(1,16,1);decode=torch.full((1,8,1),7)
        with patch.object(native,'_native_forward',side_effect=[prompt,decode,decode]) as call:
            self.assertTrue(torch.equal(candidate.direct_geometry_reference(inputs,row,{},0),prompt))
            self.assertTrue(torch.equal(candidate.direct_geometry_reference(inputs,row,{},16384),torch.full((1,16,1),7)))
            self.assertEqual([v.args[0].shape[1] for v in call.call_args_list],[16,8,8])
        with patch.object(native,'_native_forward',return_value=decode) as call:
            actual=candidate.direct_geometry_reference(inputs[:,:7],row,{},16384)
            self.assertEqual(tuple(actual.shape),(1,7,1))
            self.assertEqual(tuple(call.call_args.args[0].shape),(1,8,2))
            self.assertTrue(torch.equal(call.call_args.args[0][:,7:],torch.zeros(1,1,2)))

    def test_frozen_actual_meta_fused_specs_and_stress_input(self):
        template = json.loads((candidate.LAB / 'reports/actor93_marlin_geometry_component_v5_root_template.json').read_text())
        policy = factory.make_policy(candidate.BASE)
        expected = json.loads(json.dumps(candidate.specs_from_policy(policy)))
        self.assertEqual(template['manifest']['fused_specs'], expected)
        source = torch.load(candidate.ROOT / template['manifest']['row_artifact'], map_location='cpu', weights_only=True)
        self.assertEqual(tuple(source['reconstructed_input_row0'].shape), (1, 1, 8192))
        self.assertEqual(tuple(source['output_rows']['full_reduction_false'].shape), (5376,))
        self.assertEqual(candidate.COUNTS, (1, 8, 1024))
        self.assertEqual(len(expected), 8)
        self.assertEqual(expected['5.qkv']['group_stems'][1], expected['5.qkv']['group_stems'][2])
        self.assertTrue(all(spec['output_slice'] == [0, spec['group_shape'][0]] for spec in expected.values()))
        self.assertFalse(torch.cuda.is_initialized())

    def test_source_contract_and_execution_gates_reject_wrong_scope(self):
        manifest = json.loads((candidate.LAB / 'reports/actor93_marlin_geometry_component_v5_root_template.json').read_text())['manifest']
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'manifest.json'; path.write_text(json.dumps(manifest))
            candidate.preflight(path)
            with self.assertRaisesRegex(RuntimeError, 'output root'): candidate.execution_gate(path)
            for field, value in [('generated_M', 1), ('geometry_component_rows', 16384),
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
