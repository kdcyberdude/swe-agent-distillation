"""Source/header fixtures only; no original service helper import or execution."""
import ast
import copy
import json
import os
from pathlib import Path
import sys
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'orchestration'))
import root_original_P5_pool_retirement_template_v1 as template


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.tree = ast.parse(template.source_template())

    def test_saved_actual_four_epochs_and_effective_tuple_refusal(self):
        for ident, expected in template.EPOCHS.items():
            out = LAB / 'experiments' / ident
            owner, manifest = (json.loads((out / name).read_text()) for name in ('parent_owned_v1.json', 'manifest.json'))
            self.assertEqual((owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']), expected)
            self.assertEqual((manifest['id'], manifest['unit']), (ident, owner['unit']))
        loop = next(node for node in self.tree.body if isinstance(node, ast.For) and ast.unparse(node.target) == 'identity')
        guard = next(node for node in loop.body if isinstance(node, ast.If))
        predicate = compile(ast.Expression(guard.test), '<OWNER_PREDICATE_ONLY>', 'eval')
        epochs = {**template.EPOCHS, 'COLLECTOR_CPU_FIXTURE': (999, 123, 'a' * 32)}
        for ident, expected in epochs.items():
            row = dict(zip(('main_pid', 'main_start_ticks', 'invocation_id'), expected))
            scope = {'owner': row, 'identity': ident, 'EXPECTED_POOL_EPOCHS': epochs}
            self.assertFalse(eval(predicate, {}, scope))
            for key in row:
                self.assertTrue(eval(predicate, {}, {**scope, 'owner': {**row, key: 'changed'}}))
        self.assertLess(loop.body.index(guard), next(i for i, node in enumerate(loop.body)
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'properties'))

    def test_prescribed_sixth_group_no_retries_seed_order_only(self):
        guards = [node for node in self.tree.body if isinstance(node, ast.If)]
        self.assertEqual(len(guards), 2)
        expressions = [compile(ast.Expression(node.test), '<GROUP_PREDICATE_ONLY>', 'eval') for node in guards]
        actual = {'status': 'complete_capture', 'iteration': 6, 'terminal_attempts': 6, 'retry_count': 0,
            'episodes': [{'seed': seed} for seed in range(2026100530, 2026100536)]}
        self.assertFalse(any(eval(code, {}, {'result': actual}) for code in expressions))
        for key, value in [('status', 'failed'), ('iteration', 5), ('terminal_attempts', 5), ('retry_count', 1),
                ('episodes', list(reversed(actual['episodes'])))]:
            self.assertTrue(any(eval(code, {}, {'result': {**actual, key: value}}) for code in expressions))
        names = {node.id for node in ast.walk(self.tree) if isinstance(node, ast.Name) and node.id.startswith('PENDING_')}
        self.assertEqual(names, {'PENDING_ACTUAL_GROUP6_ID', 'PENDING_ACTUAL_GROUP6_PID',
            'PENDING_ACTUAL_GROUP6_START', 'PENDING_ACTUAL_GROUP6_INVOCATION'})

    def test_inverse_AST_only_namespace_group_epoch_guards_added(self):
        undo = copy.deepcopy(self.tree)
        undo.body = [node for node in undo.body if not isinstance(node, ast.If) and not
            (isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in ('result', 'EXPECTED_POOL_EPOCHS'))]
        loop = next(node for node in undo.body if isinstance(node, ast.For) and ast.unparse(node.target) == 'identity')
        loop.body = [node for node in loop.body if not isinstance(node, ast.If)]
        reverse = {value: key for key, value in template.REPLACEMENTS.items()}
        class Undo(ast.NodeTransformer):
            def visit_Constant(inner, node):
                if type(node.value) is str and node.value in reverse:
                    node.value = reverse[node.value]
                return node
            def visit_Name(inner, node):
                return ast.copy_location(ast.Constant('FRESHHEADPP1THREEFASTAPI5ITER2B'), node) \
                    if node.id == 'PENDING_ACTUAL_GROUP6_ID' else node
        self.assertEqual(ast.dump(Undo().visit(undo), include_attributes=False),
            ast.dump(ast.parse(template.ORIGINAL.read_text()), include_attributes=False))
        compile(self.tree, '<UNEXECUTED_SOURCE_ONLY>', 'exec')


if __name__ == '__main__': unittest.main()
