import ast
import copy
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import actor93_marlin_o_projection_component_5090_v1 as candidate


class SameComponent5090CPUChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((candidate.original.LAB / 'reports'
            / 'actor93_marlin_o_projection_component_5090_v1_root_template.json').read_text())['manifest']

    def preflight(self, manifest):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'manifest.json'
            path.write_text(json.dumps(manifest))
            return candidate.preflight(path)

    def test_exact_math_helpers_and_private_hardware_binding(self):
        for name in ('load_component', 'prepare_native', 'compare', 'tensor_sha', 'require'):
            self.assertIs(candidate._namespace[name].__code__, getattr(candidate.original, name).__code__)
        for function in (candidate.original.execution_gate, candidate.original.run):
            tree = ast.parse(inspect.getsource(function))
            slices = [node for node in ast.walk(tree) if isinstance(node, ast.Subscript)
                and ast.unparse(node) == 'identities.EXPECTED_GPUS[2:5]']
            self.assertEqual(len(slices), 1)
        self.assertEqual(candidate.SELECTED_GPUS,
            tuple(candidate.identities.EXPECTED_GPUS[index] for index in (0, 1, 5)))
        self.assertIs(candidate._component_run.__globals__['SELECTED_GPUS'], candidate.SELECTED_GPUS)
        self.assertIs(candidate._namespace['execution_gate'].__globals__['preflight'], candidate.preflight)
        self.assertEqual(candidate.original.IDENT, 'ACTOR93MARLINOPROJECTIONCOMPONENT1')
        self.assertEqual(len(candidate.identities.EXPECTED_GPUS), 6)

    def test_exact_source_stat_scope_and_4090_raw_receipts(self):
        manifest, _ = self.preflight(self.manifest)
        self.assertEqual(manifest['resource_request']['physical_gpu_indices'], [0, 1, 5])
        self.assertEqual(manifest['resource_request']['ports'], [29744])
        self.assertEqual(manifest['resource_request']['timeout_seconds'], 600)
        self.assertEqual(manifest['resource_request']['timeout_stop_seconds'], 90)
        for item in manifest['crosshardware_reference']['ranks']:
            rows = torch.load(candidate.ROOT / item['rows'], map_location='cpu', weights_only=True)
            self.assertEqual(tuple(rows['input_row'].shape), (1, 1, 8192))
            self.assertEqual(rows['input_row'].dtype, torch.bfloat16)
            self.assertEqual(set(rows['rows']), {str(n) for n in candidate.original.COUNTS})
            for values in rows['rows'].values():
                for value in values.values():
                    self.assertEqual(tuple(value.shape), (5376,))
                    self.assertEqual(value.dtype, torch.bfloat16)
                    self.assertTrue(torch.isfinite(value).all())
        self.assertFalse(torch.cuda.is_initialized())
        self.assertNotIn('vllm', sys.modules)

    def test_wrong_device_and_changed_reference_rejected(self):
        for key, value in [('physical_gpu_indices', [2, 3, 4]), ('ports', [29741]),
                           ('cpu_threads', 10), ('gpu_uuids', ['wrong'] * 3)]:
            changed = copy.deepcopy(self.manifest)
            changed['resource_request'][key] = value
            with self.assertRaises(RuntimeError): self.preflight(changed)
        changed = copy.deepcopy(self.manifest)
        changed['crosshardware_reference']['ranks'][0]['rows_sha256'] = '0' * 64
        with self.assertRaises(RuntimeError): self.preflight(changed)
        changed = copy.deepcopy(self.manifest)
        changed['crosshardware_reference']['unknown_equality_required'] = True
        with self.assertRaises(RuntimeError): self.preflight(changed)
        self.assertFalse(torch.cuda.is_initialized())

    def test_unknown_output_equality_is_observed_not_required(self):
        result = candidate.original.compare(torch.zeros(4, dtype=torch.bfloat16),
            torch.ones(4, dtype=torch.bfloat16))
        self.assertFalse(result['exact_equal'])
        self.assertEqual(result['max_abs'], 1.)
        self.assertFalse(candidate.CONTRACT['policy_numerical_qualified'])
        self.assertEqual(candidate.CONTRACT['optimizer_steps'], 0)
        self.assertEqual(candidate.CONTRACT['backward_passes'], 0)


if __name__ == '__main__':
    unittest.main()
