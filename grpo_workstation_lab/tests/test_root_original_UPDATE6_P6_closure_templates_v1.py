"""Original CPU schedule/report/source guards only; no closure imports."""
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'orchestration'))
import root_original_UPDATE6_P6_closure_templates_v1 as c


class CPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.g = c.geometry()
    def setUp(self): self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')

    def test_actual_original_schedule_geometry_and_saved_owner(self):
        self.assertEqual((self.g['calls'], self.g['actions'], self.g['nonempty_intervals'],
            self.g['maximum_real_segment_tokens'], self.g['first_full_call_tokens'], self.g['first_full_call_actions']),
            (144, 64294, 12, 9551, 1566, 264))
        self.assertEqual(self.g['rounds'], [24] * 6); self.assertEqual(self.g['real_calls'], [24] * 6)
        self.assertEqual(self.g['dummy_calls'], [0] * 6)
        out = LAB / 'experiments/RESUMNATIVEK6UPDATE6'
        for name, digest in [('parent_owned_v1.json', '19ebca85d511c137723cb7a1a91194e421dcba2ffdaecc0fe10b731e495ec564'),
                ('manifest.json', '5356a174978ad4e5c957ebc40773c5b661d7c458fbbeb6133fa954f9579b12e8')]:
            self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), digest)
        owner = json.loads((out / 'parent_owned_v1.json').read_text())
        self.assertEqual((owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']), c.UPDATE6_EPOCH)

    def test_effective_real_call_loss_action_and_owner_guards(self):
        tree = c.update6_tree(self.g)
        guard = next(node.test.operand for node in ast.walk(tree) if isinstance(node, ast.If)
            and isinstance(node.test, ast.UnaryOp) and any(isinstance(child, ast.Constant)
                and child.value == 'Exact actual all6 complete update/coverage identity differs' for child in ast.walk(node)))
        check = compile(ast.Expression(guard), '<REPORT_PREDICATE_ONLY>', 'eval')
        owner = {'invocation_id': c.UPDATE6_EPOCH[2], 'control_group': '/CPU_fixture'}
        for rank in range(6):
            row = {'rank': rank, 'optimizer_steps': 1, 'rounds': 24, 'real_segments': 24, 'losses': [.1] * 24,
                'invocation_id': owner['invocation_id'], 'worker_cgroup': '0::' + owner['control_group'],
                'maximum_real_segment_tokens': 9551, 'grad_norm': 1.,
                'parity': {'calls': 144, 'actions': 64294, 'nonempty_compaction_intervals': 12}}
            scope = {'row': row, 'rank': str(rank), 'owner': owner, 'math': math}
            self.assertTrue(eval(check, {}, scope))
            for changed in ({'rounds': 23}, {'real_segments': 23}, {'losses': [.1] * 23}, {'losses': [.1] * 25},
                    {'maximum_real_segment_tokens': 9550}, {'optimizer_steps': 0},
                    {'parity': {**row['parity'], 'actions': 64293}}, {'parity': {**row['parity'], 'calls': 143}},
                    {'parity': {**row['parity'], 'nonempty_compaction_intervals': 11}}):
                self.assertFalse(eval(check, {}, {**scope, 'row': {**row, **changed}}))
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
        epoch = next(node.test for node in main.body if isinstance(node, ast.If) and any(isinstance(child, ast.Constant)
            and child.value == 'Exact originally launched UPDATE6 owner required' for child in ast.walk(node)))
        predicate = compile(ast.Expression(epoch), '<OWNER_PREDICATE_ONLY>', 'eval')
        actual = dict(zip(('main_pid', 'main_start_ticks', 'invocation_id'), c.UPDATE6_EPOCH))
        self.assertFalse(eval(predicate, {}, {'owner': actual}))
        for key in actual: self.assertTrue(eval(predicate, {}, {'owner': {**actual, key: 'wrong'}}))

    def test_inverse_AST_original_logic_prefix_six_and_pending_fresh_argv(self):
        for original_name, digest, build in [('root_close_actual_native_update5_v1.py', c.OLD_UPDATE_SHA, c.update6_tree),
                ('root_close_actual_P5_fresh_restore_v1.py', c.OLD_RESTORE_SHA, c.P6_restore_tree)]:
            original = c.checked_tree(original_name, digest); changed = build(self.g)
            if build is c.update6_tree:
                history = next(node for node in ast.walk(changed) if isinstance(node, ast.List)
                    and len(node.elts) == 6 and node.elts[-1].value == c.PREPARED_SHA)
                self.assertEqual([v.value for v in history.elts[:5]], json.loads((LAB /
                    'experiments/RESUMNATIVEK6UPDATE5/updated/training_state.json').read_text())['applied_prepared_sha256'])
                history.elts.pop()
                old_guard = next(node for node in ast.walk(original) if isinstance(node, ast.BoolOp)
                    and ast.unparse(node) == "row['rounds'] == 24 and row['real_segments'] == len(row['losses']) == (24, 24, 23, 23, 23, 23)[int(rank)]")
                class UndoGuard(ast.NodeTransformer):
                    def visit_BoolOp(inner, node):
                        if ast.unparse(node) == "row['rounds'] == 24 and row['real_segments'] == len(row['losses']) == (24, 24, 24, 24, 24, 24)[int(rank)]":
                            return copy.deepcopy(old_guard)
                        return inner.generic_visit(node)
                changed = UndoGuard().visit(changed)
            constants = {(node.lineno, node.col_offset): node for node in ast.walk(original) if isinstance(node, ast.Constant)}
            class Undo(ast.NodeTransformer):
                def visit_Constant(inner, node): return copy.deepcopy(constants.get((node.lineno, node.col_offset), node))
                def visit_Name(inner, node):
                    return copy.deepcopy(constants[(node.lineno, node.col_offset)]) if node.id.startswith('PENDING_ACTUAL_') else node
            self.assertEqual(ast.dump(Undo().visit(changed), include_attributes=False), ast.dump(original, include_attributes=False))
        template = json.loads((LAB / 'reports/root_original_UPDATE6_P6_unexecuted_source_templates_v1.json').read_text())
        fresh = ast.parse(template['P6_restore_source_TEMPLATE_DO_NOT_EXECUTE'])
        self.assertEqual({n.id for n in ast.walk(fresh) if isinstance(n, ast.Name) and n.id.startswith('PENDING_')},
            {'PENDING_ACTUAL_P6_PID', 'PENDING_ACTUAL_P6_START', 'PENDING_ACTUAL_P6_INVOCATION', 'PENDING_ACTUAL_P6_ADAPTER_SHA'})
        old = json.loads((LAB / 'reports/future_original_V6_native_p5_PP1_pool_group6_ROOT_argv_template_v1.json').read_text())
        argv = old['ROOT_prepool_original_fresh_P5_restore_argv_template']
        expected = [v.replace('RESUMNATIVEK6RESTOREV6P5', 'RESUMNATIVEK6RESTOREV6P6').replace('RESUMNATIVEK6UPDATE5', 'RESUMNATIVEK6UPDATE6') for v in argv]
        self.assertEqual(template['ROOT_original_fresh_P6_restore_argv_template'], expected)
        self.assertEqual(sum(a != b for a, b in zip(argv, expected)), 2)
        self.assertEqual(template['ROOT_parent_environment'], old['ROOT_parent_environment'])
        compile(fresh, '<PENDING_SOURCE_ONLY>', 'exec')


if __name__ == '__main__': unittest.main()
