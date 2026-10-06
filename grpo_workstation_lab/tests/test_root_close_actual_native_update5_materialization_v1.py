"""Inspect source only; never import or execute the UPDATE5 closure helper."""
import ast
import hashlib
import json
import os
from pathlib import Path
import unittest

LAB = Path(__file__).resolve().parents[1]
TEMPLATE = LAB / 'reports/root_original_UPDATE5_P5_unexecuted_source_templates_v1.json'
SOURCE = LAB / 'orchestration/root_close_actual_native_update5_v1.py'
OWNER = LAB / 'experiments/RESUMNATIVEK6UPDATE5/parent_owned_v1.json'
MANIFEST = OWNER.with_name('manifest.json')
VALUES = {'PENDING_ACTUAL_UPDATE5_PID': 661005,
    'PENDING_ACTUAL_UPDATE5_START': 7937652,
    'PENDING_ACTUAL_UPDATE5_INVOCATION': '067cda4052e34fbe9b588210db2d121e'}


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.original = ast.parse(json.loads(TEMPLATE.read_text())['update5_source_TEMPLATE_DO_NOT_EXECUTE'])
        self.actual = ast.parse(SOURCE.read_text())

    def test_actual_saved_owner_manifest_and_template_exact_hashes(self):
        for path, digest in ((TEMPLATE, 'a7f13e224438051125fd6bc430cf856b6518d6d06ffed211af6aba5dea0f9677'),
                (OWNER, '6740cf46ea8ea751692975e7b2eae57fa33336467c9a1a57f27955ca352ba529'),
                (MANIFEST, 'fc05096600a8e36d5919cf28c8093344d9e5328eb33b1770f8af0aed56d22536')):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        owner, manifest = json.loads(OWNER.read_text()), json.loads(MANIFEST.read_text())
        self.assertEqual((owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']), tuple(VALUES.values()))
        self.assertEqual(manifest['id'], 'RESUMNATIVEK6UPDATE5')
        self.assertEqual(manifest['unit'], owner['unit'])
        self.assertIn('native-p4', owner['cmdline'])
        self.assertIn('native-p5', owner['cmdline'])

    def test_exact_three_placeholder_bindings_and_inverse_AST(self):
        reverse = {value: name for name, value in VALUES.items()}
        seen = {name: 0 for name in VALUES}
        class Undo(ast.NodeTransformer):
            def visit_Constant(inner, node):
                if type(node.value) in (str, int) and node.value in reverse:
                    name = reverse[node.value]
                    seen[name] += 1
                    return ast.copy_location(ast.Name(name, ast.Load()), node)
                return node
        undone = Undo().visit(self.actual)
        self.assertEqual(seen, {name: 1 for name in VALUES})
        self.assertEqual(ast.dump(undone, include_attributes=False), ast.dump(self.original, include_attributes=False))
        compile(ast.parse(SOURCE.read_text()), '<CPU_SOURCE_ONLY>', 'exec')
        self.assertFalse(any(isinstance(node, ast.Name) and node.id.startswith('PENDING_ACTUAL_')
            for node in ast.walk(ast.parse(SOURCE.read_text()))))

    def test_effective_owner_tuple_refuses_each_changed_epoch_field(self):
        main = next(node for node in self.actual.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
        guard = next(node for node in main.body if isinstance(node, ast.If)
            and any(isinstance(child, ast.Constant) and child.value == 'Exact originally launched UPDATE5 owner required'
                for child in ast.walk(node)))
        code = compile(ast.Expression(guard.test), '<EXACT_OWNER_PREDICATE_ONLY>', 'eval')
        owner = json.loads(OWNER.read_text())
        self.assertFalse(eval(code, {}, {'owner': owner}))
        for key, value in (('main_pid', 661006), ('main_start_ticks', 7937653), ('invocation_id', 'wrong')):
            self.assertTrue(eval(code, {}, {'owner': {**owner, key: value}}))
        text = SOURCE.read_text()
        self.assertIn('(24, 24, 23, 23, 23, 23)[int(rank)]', text)
        self.assertIn("'fresh_all6_resume_verified': False", text)
        self.assertIn("add_argument('--execute', action='store_true')", text)


if __name__ == '__main__':
    unittest.main()
