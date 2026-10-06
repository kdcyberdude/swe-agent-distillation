"""CPU checks for generated-code mapping and pass-through row observation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import torch
import compiled93_first_divergence_observer_v1 as actor
from literal_learner_first_divergence_capture_v1 import LearnerRows, native_chunk_M_recorder


class TraceTests(unittest.TestCase):
    def tearDown(self):
        sys.settrace(None)
        actor._CONTEXT = None
        actor._CAPTURE_SCOPE = False
        actor._PLANS.clear()
        actor._PENDING.clear()
        actor._COPIES.clear()
        actor._WEIGHTS.clear()
        actor._CAPTURE_BYTES = 0
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_compiled_source_contains_mapped_native_and_norm_operations(self):
        cache = LAB / 'experiments/QATSERVICEV93/cache/vllm/torch_compile_cache/torch_aot_compile/92ef8e480fcb140d910c7ae71cad377fc6a84d0c44384bc557d084385256d0f8/inductor_cache/b4/cb4tj7gyp676lq6d2trgyovdtqo4lzng6blc53zitk3664trn2pi.py'
        plan = actor.generated_plan(cache)
        native = [row for row in plan['operations'].values() if row['family'] == 'marlin']
        self.assertTrue(native)
        self.assertTrue(any('qkv' not in row['expression'] and '16384, 5376' in row['expression'] for row in native))
        self.assertTrue(any(row['family'] == 'triton' and any(p['written'] for p in row['pointers']) for row in plan['operations'].values()))

    def test_observation_preserves_actual_output_and_distinct_layer_identity(self):
        source = '''class Runner:
    def call(self, args):
        inputs, packed = args
        buf = torch.ops._C.marlin_gemm.default(inputs, None, packed)
        return buf
'''
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory(prefix='compiled93-first-div-CPU-') as directory:
            path = Path(directory) / 'generated.py'
            path.write_text(source)
            fake = SimpleNamespace(ops=SimpleNamespace(_C=SimpleNamespace(marlin_gemm=SimpleNamespace(default=lambda x, _none, q: x * q))))
            namespace = {'torch': fake}
            exec(compile(source, str(path), 'exec'), namespace)
            actor._CONFIG = {'cache_root': directory, 'maximum_row_copy_bytes_per_rank': 32 * 1024**2}
            actor._TORCH = torch
            actor._CONTEXT = {'physical_M': 8, 'selected_batch_row': 0}
            runner = namespace['Runner']()
            x = torch.arange(8 * 16, dtype=torch.float32).reshape(8, 16)
            packed = torch.tensor(2.)
            for layer in (0, 1):
                actor._WEIGHTS[packed.data_ptr()] = [f'model.layers.{layer}.self_attn.qkv_proj.weight_packed']
                sys.settrace(actor.trace)
                try:
                    actual = runner.call([x, packed])
                finally:
                    sys.settrace(None)
                self.assertTrue(torch.equal(actual, x * 2))
            self.assertEqual(len(actor._COPIES), 4)
            outputs = [item for item in actor._COPIES.values() if item['metadata']['side'] == 'output']
            self.assertEqual({item['metadata']['layer_indices'][0] for item in outputs}, {0, 1})
            self.assertTrue(all(torch.equal(item['tensor'], (x * 2)[:1]) for item in outputs))

    def test_chunked_learner_rows_keep_actual_query_position(self):
        rows = LearnerRows(query_position=10)
        x = torch.arange(24, dtype=torch.bfloat16).reshape(1, 12, 2)
        rows.save('layer_00.gate_proj', x[:, :8], 'input')
        rows.save('layer_00.gate_proj', x[:, 8:], 'input')
        self.assertTrue(torch.equal(rows.rows['layer_00.gate_proj.input'], x[:, 10:11].reshape(1, 2)))
        self.assertEqual(rows.records[0]['physical_M'], 4)
        self.assertEqual(rows.records[0]['token_chunk_offset'], 8)

    def test_native_chunk_recorder_returns_original_tensor_and_restores(self):
        from types import SimpleNamespace
        value = torch.ones(1, 8, 4)
        original = lambda _inputs, _spec: value
        native = SimpleNamespace(_native_forward=original)
        records = []
        restore = native_chunk_M_recorder(native, records.append)
        spec = {'stem': 'q', 'group_stems': ('q', 'k', 'k'), 'group_shape': (4, 4), 'output_slice': (0, 4)}
        self.assertIs(native._native_forward(value, spec), value)
        restore()
        self.assertIs(native._native_forward, original)
        self.assertEqual(records[0]['physical_M'], 8)


if __name__ == '__main__':
    unittest.main()
