"""Only source and immutable metadata; no pool closure or service imports."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'orchestration'))
import root_close_actual_PP1_p5_pool_v1 as helper


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.actual = ast.parse(helper.closure_source())

    def test_exact_four_collector_bindings_inverse_AST(self):
        original = ast.parse(json.loads(helper.TEMPLATE.read_text())['source'])
        reverse = {value: key for key, value in helper.BINDINGS.items()}; seen = dict.fromkeys(helper.BINDINGS, 0)
        class Undo(ast.NodeTransformer):
            def visit_Constant(inner, node):
                if type(node.value) in (str, int) and node.value in reverse:
                    name = reverse[node.value]; seen[name] += 1
                    return ast.copy_location(ast.Name(name, ast.Load()), node)
                return node
        self.assertEqual(ast.dump(Undo().visit(self.actual), include_attributes=False), ast.dump(original, include_attributes=False))
        self.assertEqual(seen, {'PENDING_ACTUAL_GROUP6_ID': 2, 'PENDING_ACTUAL_GROUP6_PID': 1,
            'PENDING_ACTUAL_GROUP6_START': 1, 'PENDING_ACTUAL_GROUP6_INVOCATION': 1})
        compile(ast.parse(helper.closure_source()), '<SOURCE_ONLY>', 'exec')
        self.assertNotIn('s', vars(helper))
        self.assertIn("add_argument('--execute', action='store_true')", Path(helper.__file__).read_text())

    def test_exact_saved_collector_owner_manifest_and_actual_native_pool(self):
        out = LAB / 'experiments/FRESHHEADPP1THREEFASTAPI5ITER6'
        paths = [(out / 'parent_owned_v1.json', 'f50d7b6673e5b843bae530153692f6a5d83fa0824dcf1c0fec7e301353fb8ded'),
            (out / 'manifest.json', '260692549c7d555b4738d1e99c561552a69be0dd85907d2816b338bbadcaea56'),
            (LAB / 'orchestration/native_p5_actual_qualified_PP1_pool_v1.json',
                '6afe0309a268722120afd594bdab1bcce07452395578434367b348de7647dc1f')]
        for path, expected in paths:
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        owner, manifest = (json.loads((out / name).read_text()) for name in ('parent_owned_v1.json', 'manifest.json'))
        self.assertEqual((owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']), (711554, 8530121, '0b598543b3fd4e92b98dc812bcaf85e8'))
        self.assertEqual((manifest['id'], manifest['unit']), (out.name, owner['unit']))

    def test_materialized_allfive_tuple_guard_before_actions(self):
        expected = next(node for node in self.actual.body if isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0]) == 'EXPECTED_POOL_EPOCHS')
        epochs = eval(compile(ast.Expression(expected.value), '<METADATA_ONLY>', 'eval'))
        self.assertEqual(len(epochs), 5)
        loop = next(node for node in self.actual.body if isinstance(node, ast.For) and ast.unparse(node.target) == 'identity')
        guard = next(node for node in loop.body if isinstance(node, ast.If))
        predicate = compile(ast.Expression(guard.test), '<OWNER_PREDICATE_ONLY>', 'eval')
        for ident, epoch in epochs.items():
            owner = json.loads((LAB / 'experiments' / ident / 'parent_owned_v1.json').read_text())
            scope = {'identity': ident, 'owner': owner, 'EXPECTED_POOL_EPOCHS': epochs}
            self.assertEqual((owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']), epoch)
            self.assertFalse(eval(predicate, {}, scope))
            for key in ('main_pid', 'main_start_ticks', 'invocation_id'):
                self.assertTrue(eval(predicate, {}, {**scope, 'owner': {**owner, key: 'wrong'}}))
        self.assertLess(loop.body.index(guard), next(i for i, node in enumerate(loop.body)
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'properties'))


if __name__ == '__main__': unittest.main()
