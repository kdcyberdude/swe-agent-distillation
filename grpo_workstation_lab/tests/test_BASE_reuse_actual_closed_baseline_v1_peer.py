"""Independent CPU boundary checks; no new historical or matched-pair claim."""
import ast
import copy
import inspect
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G / 'orchestration'))
import BASE_reuse_actual_closed_baseline_v1 as reader


class HistoricalBaselinePeer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.loaded = []
        original = torch.load

        def tracked_load(path, *args, **kwargs):
            path = Path(path)
            if path.parent == reader.BASELINE / 'updated' and path.name.startswith('optimizer-'):
                raise AssertionError('Updated DTensor optimizer must never be CPU-unpickled')
            cls.loaded.append(path)
            return original(path, *args, **kwargs)

        with patch.object(torch, 'load', tracked_load):
            cls.verified = reader.verify_baseline()

    def test_actual_loads_are_only_plain_initial_and_rng_state(self):
        expected = {reader.BASELINE / 'update/initial_state' / f'{kind}-rank{rank}.pt'
            for rank in range(6) for kind in ('optimizer', 'rng')}
        expected.update(reader.BASELINE / 'updated' / f'rng-rank{rank}.pt' for rank in range(6))
        self.assertEqual(set(self.loaded), expected)
        self.assertEqual(len(self.loaded), 18)
        import torch
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(torch.distributed.is_initialized())

    def test_effective_single_arm_code_is_exact_original_inner_body(self):
        tree = ast.parse(inspect.getsource(reader.cycle.compare_completed))
        loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For)
            and ast.unparse(node.target) == '(arm, update)')
        function = ast.parse('def verify(baseline):\n for rank in map(str, range(6)):\n  arm = baseline\n  update = baseline["rows"]["update"][rank]\n').body[0]
        function.body[0].body.extend(copy.deepcopy(loop.body))
        namespace = dict(reader.cycle.compare_completed.__globals__)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
            str(Path(reader.__file__)), 'exec'), namespace)
        effective, expected = reader._original_single_arm_checks, namespace['verify']
        self.assertEqual(effective.__code__, expected.__code__)
        for key in expected.__code__.co_names:
            if key in expected.__globals__:
                self.assertIs(effective.__globals__[key], expected.__globals__[key])
        self.assertFalse(any(isinstance(value, types.CodeType) and value.co_name == 'compare_completed'
            for value in effective.__code__.co_consts))

    def test_restore_state_and_individual_strict_limits_refuse(self):
        for key, value in [('CPU_CUDA_RNG_exact', False), ('exported_vs_restored_scores_exact', False),
            ('adapter_sha256', '0' * 64), ('optimizer_state', {}), ('CPU_CUDA_RNG', {})]:
            rows = copy.deepcopy(self.verified['rows'])
            rows['restore']['5'][key] = value
            with self.assertRaises(RuntimeError):
                reader._original_single_arm_checks({'rows': rows})
        for key, value in [('mean_abs_error', .0200001), ('max_abs_error', .1000001),
            ('mean_abs_error', float('nan')), ('max_abs_error', float('nan'))]:
            rows = copy.deepcopy(self.verified['rows'])
            rows['update']['3']['backward']['original_native_audit'][key] = value
            with self.assertRaises(RuntimeError):
                reader._original_single_arm_checks({'rows': rows})

    def test_exact_candidate_sources_match_without_base_payloads(self):
        packet = json.loads((G / 'reports/BASE_reuse_actual_closed_baseline_v1_CPU_candidate.json').read_text())
        self.assertEqual(len(packet['source_sha256']), 342)
        self.assertEqual(len(packet['historical_artifacts_sha256']), 84)
        for relative, digest in packet['source_sha256'].items():
            path = reader.R / relative
            self.assertFalse(path.name.startswith('model') and path.suffix == '.safetensors')
            self.assertEqual(reader.stream_sha(path), digest, relative)


if __name__ == '__main__':
    unittest.main()
