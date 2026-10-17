"""Use real generated source while never importing or executing Torch/CUDA."""
import ast
import copy
import sys
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'review/e2b_cuda_graph_observation_v28'))
from inventory import audit
from observer import Capture, bind, prepare


class Tests(unittest.TestCase):
    def test_actual_native_wrappers_preserve_every_math_statement_and_dead_tensor_lifetime(self):
        records = audit()
        self.assertEqual(len(records), 8)
        for row in records:
            source = Path(row['path']).read_text()
            result = prepare(source, row['sha256'], row['points'])
            names = {n.id for n in ast.walk(result) if isinstance(n, ast.Name)}
            self.assertIn('__native_boundary_copy__', names)
            # All injected arguments still exist before their native deletion.
            def walk(block, deleted):
                for node in block:
                    if isinstance(node, ast.Delete):
                        deleted.update(n.id for n in node.targets if isinstance(n, ast.Name))
                    if isinstance(node, ast.Assign):
                        deleted.difference_update(n.id for n in node.targets if isinstance(n, ast.Name))
                    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == '__native_boundary_copy__':
                        self.assertFalse(deleted & {n.id for n in ast.walk(node) if isinstance(n, ast.Name)})
                    if isinstance(node, ast.With):
                        walk(node.body, set(deleted))
            walk(result.body[0].body, set())
        self.assertNotIn('torch', sys.modules)

    def test_changed_source_launch_or_coverage_rejects(self):
        row = audit()[0]
        source = Path(row['path']).read_text()
        with self.assertRaises(ValueError):
            prepare(source + '\n', row['sha256'], row['points'])
        changed = copy.deepcopy(row['points']); changed[1]['launch'] += ' '
        with self.assertRaises(ValueError):
            prepare(source, row['sha256'], changed)
        with self.assertRaises(ValueError):
            prepare(source, row['sha256'], row['points'][:2])

    def test_positions_come_from_actual_compiled_arguments_without_runner_fields(self):
        found = set(); unavailable = 0
        for row in audit():
            module = prepare(Path(row['path']).read_text(), row['sha256'], row['points'])
            calls = [n for n in ast.walk(module) if isinstance(n, ast.Call) and ast.unparse(n.func) == '__native_boundary_copy__']
            self.assertEqual(len(calls), 3)
            for call in calls:
                position = call.args[5]
                if isinstance(position, ast.Constant):
                    self.assertIsNone(position.value); unavailable += 1
                else:
                    self.assertIn(position.id, ('arg17_1', 'arg18_1')); found.add(position.id)
        self.assertEqual(found, {'arg17_1', 'arg18_1'})
        self.assertEqual(unavailable, 3)

    def test_private_method_reuses_original_instance_and_globals_without_mutating_either(self):
        class Runner:
            def call(self, args):
                return args
        runner = Runner()
        original = runner.call
        module = ast.parse('def call(self, args):\n    __native_boundary_copy__(*args)\n    return args\n')
        seen = []
        method = bind(module, original, lambda *a: seen.append(a), 'fixture')
        self.assertIs(method.__self__, runner)
        self.assertEqual(method([1, 2]), [1, 2])
        self.assertEqual(seen, [(1, 2)])
        self.assertIs(runner.call.__func__, original.__func__)
        self.assertNotIn('__native_boundary_copy__', original.__func__.__globals__)

    def test_copy_enqueues_to_owned_storage_on_native_stream_and_does_not_keep_sources(self):
        events = []
        class Tensor:
            dtype = 'bf16'
            shape = (1, 12)
            device = 'cuda:0'
            def data_ptr(self): return 123
            def is_contiguous(self): return True
            def __getitem__(self, key): return self
        class Owned(Tensor):
            def copy_(self, value): events.append('copy')
            def add_(self, value): events.append('count')
        source, weight = Tensor(), Tensor()
        source_ref, weight_ref = weakref.ref(source), weakref.ref(weight)
        capture = Capture.__new__(Capture)
        positions = Tensor(); positions.shape = (1,); positions.dtype = 'i64'
        capture.epoch = Owned(); capture.armed = True
        capture.weights = {('gate', 123): 0}; capture.bindings = {}
        capture.rows = {(0, 'gate_output'): dict(value=Owned(), position=Owned(), epoch=Owned(), count=Owned(), captured=False, armed_host_calls=0)}
        fake = NS(bfloat16='bf16', int64='i64', cuda=NS(current_stream=lambda: NS(cuda_stream=17), is_current_stream_capturing=lambda: True))
        with patch.dict(sys.modules, torch=fake):
            capture.copy('original', {}, 'gate_output', source, weight, 17, 1, positions, 'extern_kernels.mm')
            self.assertEqual(events, ['copy', 'copy', 'copy', 'count'])
            with self.assertRaises(ValueError):
                capture.copy('original', {}, 'gate_output', source, weight, 99, 1, positions, 'extern_kernels.mm')
            with self.assertRaises(ValueError):
                capture.copy('original', {}, 'gate_output', source, weight, 17, 1, positions, 'different_kernel')
            with self.assertRaises(ValueError):
                capture.copy('original', {}, 'gate_output', source, weight, 17, 1, None, 'extern_kernels.mm')
        del source, weight
        self.assertIsNone(source_ref()); self.assertIsNone(weight_ref())
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__':
    unittest.main()
