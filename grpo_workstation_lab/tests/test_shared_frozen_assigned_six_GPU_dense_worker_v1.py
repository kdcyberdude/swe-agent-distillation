"""GPU-dense transfer/backend seam only; synthetic CPU objects, no Torch."""
import ast
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch
LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import shared_frozen_assigned_six_GPU_dense_worker_v1 as worker
import shared_frozen_assigned_six_preparation_worker_v1 as old
PROVIDER = LAB / 'adapters/shared_frozen_native_provider_v1.py'
original_tree = ast.parse(PROVIDER.read_text())
original = next(node for node in original_tree.body if isinstance(node, ast.FunctionDef) and node.name == 'build_dense_creator')
SOURCE = ast.unparse(original)

class Tensor:
    def __init__(self, name, device, dtype, events, failure=False):
        self.name, self.device, self.dtype, self.events, self.failure = name, SimpleNamespace(type=device), dtype, events, failure
    def to(self, *, device=None, dtype=None, non_blocking=None):
        self.events.append((self.name, device, dtype, non_blocking))
        if self.failure and device == 'cpu': raise ValueError('D2H failure')
        return Tensor(self.name, device or self.device.type, dtype or self.dtype, self.events, self.failure)

class CPU(unittest.TestCase):
    def test_default_no_actions_and_owned_function_defaults(self):
        with patch.object(sys, 'argv', ['worker']), contextlib.redirect_stdout(io.StringIO()) as out:
            worker.main()
        row = json.loads(out.getvalue())
        self.assertEqual(row['GPU_runtime_actions'], 0); self.assertFalse(row['Torch_imported'])
        self.assertEqual(worker.IDENT, 'SHAREDFROZENASSIGNEDSIXGPUDENSE1')
        self.assertEqual(worker.CONTRACT['TORCH_peak_limit_bytes'], old.CONTRACT['TORCH_peak_limit_bytes'])
        for name in ('worker', 'assignment', 'require_complete', '_original_execution_gate', 'main'):
            fn = getattr(worker, name); source = getattr(old, name.removeprefix('_original_'))
            self.assertEqual(fn.__code__.co_code, source.__code__.co_code)
            self.assertEqual(fn.__defaults__, source.__defaults__)
            self.assertIs(fn.__globals__, vars(worker))
        self.assertNotIn('torch', sys.modules)

    def test_inverse_AST_keeps_original_library_and_all_numeric_statements(self):
        tree = worker.gpu_dense_tree(SOURCE)
        loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For))
        wanted = {ast.dump(node, include_attributes=False) for node in next(n for n in ast.walk(original) if isinstance(n, ast.For)).body}
        # Strip only inserted transfer/timer/CPUshape guard statements.
        loop.body = [node for node in loop.body if ast.dump(node, include_attributes=False) in wanted]
        loop.iter = ast.parse("plan['specs'].items()", mode='eval').body
        self.assertEqual(ast.dump(tree.body[0], include_attributes=False), ast.dump(original, include_attributes=False))
        self.assertNotIn('torch', sys.modules)

    def test_actual_transformed_dense_body_preserves_CPUshape_BF16_and_blocking_D2H(self):
        for failed in (False, True):
            with self.subTest(failed=failed), tempfile.TemporaryDirectory() as directory:
                base = Path(directory); (base / 'config.json').write_text(json.dumps({'quantization_config': {}}))
                events = []; copies = []
                packed = {name: Tensor(name, 'cpu', dtype, events) for name, dtype in
                    [('weight_packed', 'int32'), ('weight_scale', 'bfloat16'), ('weight_shape', 'int64')]}
                class Compressor:
                    @staticmethod
                    def decompress(values, scheme):
                        self.assertEqual(values['weight_packed'].device.type, 'cuda:2')
                        self.assertEqual(values['weight_packed'].dtype, 'int32')
                        self.assertEqual(values['weight_scale'].device.type, 'cuda:2')
                        self.assertEqual(values['weight_scale'].dtype, 'bfloat16')
                        self.assertIs(values['weight_shape'], packed['weight_shape'])
                        events.append(('original-library-decompress',))
                        return {'weight': Tensor('weight', 'cuda:2', 'bfloat16', events, failed)}
                class Reader:
                    def __enter__(self): return self
                    def __exit__(self, *args): pass
                    def get_tensor(self, key): return packed[key.split('.')[-1]]
                scheme = SimpleNamespace(weights=SimpleNamespace(num_bits=4, group_size=32, symmetric=True))
                modules = {'compressed_tensors.compressors.pack_quantized.base': SimpleNamespace(PackedQuantizationCompressor=Compressor),
                    'compressed_tensors.quantization': SimpleNamespace(QuantizationConfig=SimpleNamespace(model_validate=lambda x: SimpleNamespace(config_groups={'group_0': scheme}))),
                    'safetensors': SimpleNamespace(safe_open=lambda *args, **kwargs: Reader())}
                plan = {'specs': {'fixture': {'path': '/synthetic', 'checkpoint_stat': [1, 2], 'stem': 'fixture'}}}
                timings = {name: 0 for name in ('GPU_H2D_submission_and_block_ns', 'GPU_decompress_CPU_submission_ns', 'blocking_D2H_ns')}
                def copied(backing, actual_plan, name, value):
                    self.assertEqual(value.device.type, 'cpu'); self.assertEqual(value.dtype, 'bfloat16'); copies.append(name); return 'synthetic-hash'
                ns = {'Path': Path, 'json': json, 'require': worker.require, 'native': SimpleNamespace(BASE=base, checkpoint_stat=lambda path: (1, 2)),
                    '_checked_plan': lambda x: x, 'assigned_specs': lambda x: x['specs'], 'assigned_dense_device': 'cuda:2',
                    'timings': timings, 'time': worker.time, 'torch': SimpleNamespace(bfloat16='bfloat16'), '_copy_creator': copied}
                exec(compile(worker.gpu_dense_tree(SOURCE), 'CPU-fixture', 'exec'), ns)
                with patch.dict(sys.modules, modules):
                    if failed:
                        with self.assertRaisesRegex(ValueError, 'D2H'): ns['build_dense_creator'](object(), plan, base)
                        self.assertEqual(copies, [])
                    else:
                        result = ns['build_dense_creator'](object(), plan, base)
                        self.assertEqual(result['tensor_sha256'], {'fixture': 'synthetic-hash'})
                        self.assertEqual(copies, ['fixture'])
                self.assertEqual(events[:2], [('weight_packed', 'cuda:2', None, False), ('weight_scale', 'cuda:2', None, False)])
                self.assertIn(('weight', None, 'bfloat16', None), events)
                self.assertIn(('weight', 'cpu', None, False), events)
        self.assertNotIn('torch', sys.modules)

    def test_bad_namespace_refuses_before_parent_import_or_Torch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'manifest.json'; path.write_text(json.dumps({'id': old.IDENT}))
            with patch.object(worker.importlib, 'import_module') as imported:
                with self.assertRaises(ValueError): worker.execution_gate(path, 0)
                imported.assert_not_called()
        self.assertNotIn('torch', sys.modules)

if __name__ == '__main__': unittest.main()
