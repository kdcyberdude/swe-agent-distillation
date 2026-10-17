"""Verify full-model selection of the real-input-qualified GELU callback."""
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import unittest
import decode_graph_v3
from lowerer import E2BLowerer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]


class Tensor:
    def __init__(self, shape):
        self.shape = tuple(shape)
        self.num_dims = len(shape)


class Runtime:
    def __init__(self):
        self.calls = []

    def new_tensor(self, shape, **kwargs):
        return Tensor(shape)

    def gemma4_elementwise_layer(self, mode, x, out, other=None, aux=0):
        self.calls.append((mode, x.shape, out.shape, other, aux))

    def unexpected(self, *args):
        raise AssertionError('GELU lowering invoked an unrelated operation')

    gemma4_rmsnorm_layer = unexpected
    gemma4_rope_layer = unexpected
    gemma4_linear_layer = unexpected


class Tests(unittest.TestCase):
    def config(self):
        return json.loads((ROOT / 'models/gemma-4-E2B-it/config.json').read_text())

    def test_every_mlp_selects_the_verified_fused_product_at_its_actual_width(self):
        graph = decode_graph_v3.graph(self.config())
        runtime = Runtime()
        symbols = {task.inputs[0]: Tensor((1, 2 * task.shape[-1]))
            for task in graph.tasks if task.op == 'gelu_tanh_mul'}
        lowerer = E2BLowerer(runtime, symbols, 'bf16', 'fp32', runtime.unexpected, runtime.unexpected)
        for task in graph.tasks:
            if task.op == 'gelu_tanh_mul':
                lowerer.emit(task)
        self.assertEqual(len(runtime.calls), 35)
        self.assertEqual(runtime.calls, [(10, (1, 12288), (1, 6144), None, 0)] * 15
            + [(10, (1, 24576), (1, 12288), None, 0)] * 20)

    def test_original_model_inputs_operations_and_shared_kv_topology_are_preserved(self):
        spec = importlib.util.spec_from_file_location('original_e2b_graph', HERE.parent / 'device_v3/decode_graph_v3.py')
        original = importlib.util.module_from_spec(spec)
        import sys
        sys.modules[spec.name] = original
        spec.loader.exec_module(original)
        old = original.graph(self.config())
        new = decode_graph_v3.graph(self.config())
        self.assertEqual(len(new.tasks), 909)
        self.assertEqual(sum(task.op == 'kv_store' for task in new.tasks), 15)
        self.assertEqual(sum(task.op == 'gemma_attention' and task.attrs['read_only'] for task in new.tasks), 20)
        for before, after in zip(old.tasks, new.tasks, strict=True):
            row = asdict(after)
            if after.op == 'gelu_tanh_mul':
                self.assertFalse(row['attrs']['bf16_gate_before_mul'])
                row['attrs']['bf16_gate_before_mul'] = True
            self.assertEqual(asdict(before), row)


if __name__ == '__main__':
    unittest.main()
