"""V2 geometry and all-PP witness checks; retain the four unchanged V1 checks."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import torch
import compiled93_first_divergence_observer_v2 as v2
from test_compiled93_first_divergence_observer_v1 import TraceTests


class V2Tests(unittest.TestCase):
    def test_captured_graph_M_is_recorded_for_each_supported_actual_shape(self):
        scope = v2._scope
        scope['_CONFIG'] = {'maximum_row_copy_bytes_per_rank': 32 * 1024**2}
        scope['_TORCH'] = SimpleNamespace(Tensor=torch.Tensor,
            cuda=SimpleNamespace(is_current_stream_capturing=lambda: True))
        scope['_CAPTURE_SCOPE'] = True
        scope['_CAPTURE_BYTES'] = 0
        scope['_COPIES'] = {}
        for M in (1, 2, 4, 8):
            value = torch.arange(M * 16).reshape(M, 16).float()
            frame = SimpleNamespace(f_locals={'selected': value},
                f_code=SimpleNamespace(co_filename='/tmp/compiled93-CPU-test.py'))
            operation = {'family': 'marlin', 'line': 7, 'source_sha256': 'CPU_fixture', 'expression': 'original()'}
            v2.make_copy(frame, operation, 'selected', 'output', ['model.layers.0.self_attn.qkv_proj.weight_packed'])
        records = list(scope['_COPIES'].values())
        self.assertEqual({r['metadata']['physical_M'] for r in records}, {1, 2, 4, 8})
        self.assertTrue(all(r['metadata']['selected_batch_row'] == 0 for r in records))
        self.assertFalse(torch.cuda.is_initialized())
        scope['_COPIES'] = {}
        scope['_CAPTURE_SCOPE'] = False
        scope['_CAPTURE_BYTES'] = 0

    def test_install_consumes_all_PP_map_without_mutating_last_PP_registration(self):
        def constants(code):
            values = []
            for value in code.co_consts:
                if hasattr(value, 'co_consts'):
                    values.extend(constants(value))
                elif isinstance(value, str):
                    values.append(value)
            return values
        values = constants(v2.install.__code__)
        self.assertIn('_grpo_trace_provenance', values)
        self.assertNotIn('_grpo_v2_requests', values)
        self.assertIn('compiled93_first_divergence_observer_config_v2', values)


if __name__ == '__main__':
    unittest.main()
