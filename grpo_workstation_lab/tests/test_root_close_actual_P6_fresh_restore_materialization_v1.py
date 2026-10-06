"""Inspect source only; never import or execute the P6 fresh closure helper."""
import ast
import hashlib
import json
import os
from pathlib import Path
import unittest

LAB = Path(__file__).resolve().parents[1]
TEMPLATE = LAB / 'reports/root_original_UPDATE6_P6_unexecuted_source_templates_v1.json'
SOURCE = LAB / 'orchestration/root_close_actual_P6_fresh_restore_v1.py'
OWNER = LAB / 'experiments/RESUMNATIVEK6RESTOREV6P6/parent_owned_v1.json'
MANIFEST = OWNER.with_name('manifest.json')
UPDATE = LAB / 'experiments/RESUMNATIVEK6UPDATE6/root_actual_complete_update_export_v1.json'
VALUES = {'PENDING_ACTUAL_P6_PID': 775894, 'PENDING_ACTUAL_P6_START': 9225969,
    'PENDING_ACTUAL_P6_INVOCATION': 'f616bbba4b0b4c4493f8b43d1587a596',
    'PENDING_ACTUAL_P6_ADAPTER_SHA': 'a0d7c75af0326f525058cd274e8b3da838bb87b3199f9439b5ad3146744b1f4c'}


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.original = ast.parse(json.loads(TEMPLATE.read_text())['P6_restore_source_TEMPLATE_DO_NOT_EXECUTE'])
        self.actual = ast.parse(SOURCE.read_text())

    def test_actual_saved_owner_export_and_template_exact_hashes(self):
        for path, digest in ((TEMPLATE, 'fa69363d134c6347e410e36db72b1f1b018077af4cad6036705f20d6d390be56'),
                (OWNER, '2c0a0aefc89c0024deb6723f1cfe93e4a49ad987fa69621be1cd4cc8ceba7a12'),
                (MANIFEST, 'c97465ec1c5095749d1f22ebb2224237fedc7d7a62d3a36f0b450293be1d4db8'),
                (UPDATE, 'b266eecb263ae36af5ef51acd38833cec1d9e6bd15a37976b0f59d82658f7faf')):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        owner, manifest, update = (json.loads(p.read_text()) for p in (OWNER, MANIFEST, UPDATE))
        self.assertEqual((owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']), tuple(list(VALUES.values())[:3]))
        self.assertEqual(manifest['id'], 'RESUMNATIVEK6RESTOREV6P6')
        self.assertEqual(owner['unit'], manifest['unit'])
        self.assertIn(str(LAB / 'adapters/resum_native_K6_restore_only_v2.py'), owner['cmdline'])
        self.assertEqual(update['adapter_tensor_sha256'], VALUES['PENDING_ACTUAL_P6_ADAPTER_SHA'])
        self.assertEqual(update['status'], 'pass_update_export_only')

    def test_exact_four_placeholder_bindings_and_inverse_AST(self):
        reverse = {value: name for name, value in VALUES.items()}; seen = dict.fromkeys(VALUES, 0)
        class Undo(ast.NodeTransformer):
            def visit_Constant(inner, node):
                if type(node.value) in (str, int) and node.value in reverse:
                    name = reverse[node.value]; seen[name] += 1
                    return ast.copy_location(ast.Name(name, ast.Load()), node)
                return node
        self.assertEqual(ast.dump(Undo().visit(self.actual), include_attributes=False),
            ast.dump(self.original, include_attributes=False))
        self.assertEqual(seen, dict.fromkeys(VALUES, 1))
        fresh = ast.parse(SOURCE.read_text()); compile(fresh, '<SOURCE_ONLY>', 'exec')
        self.assertFalse(any(isinstance(node, ast.Name) and node.id.startswith('PENDING_ACTUAL_') for node in ast.walk(fresh)))

    def test_effective_owner_epoch_and_original_all6_state_score_gates(self):
        main = next(node for node in self.actual.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
        guard = next(node for node in main.body if isinstance(node, ast.If) and any(isinstance(child, ast.Constant)
            and child.value == 'Exact original p2 fresh resume owner required' for child in ast.walk(node)))
        predicate = compile(ast.Expression(guard.test), '<EXACT_OWNER_PREDICATE_ONLY>', 'eval')
        owner = json.loads(OWNER.read_text()); self.assertFalse(eval(predicate, {}, {'owner': owner}))
        for key, value in (('main_pid', 775895), ('main_start_ticks', 9225970), ('invocation_id', 'wrong')):
            self.assertTrue(eval(predicate, {}, {'owner': {**owner, key: value}}))
        text = SOURCE.read_text()
        for required in ("row['updates_completed_unchanged'] == 6", "row['optimizer_steps'] == 0",
                "row['input_tokens'] == 1566", "row['sampled_actions'] == len(row['sampled_action_scores']) == 264",
                "row['CPU_CUDA_RNG_exact'] is True", "row['exported_vs_restored_scores_exact'] is True",
                "set(row['optimizer_state']['optimizer_step_values']) == {6.0}",
                "'all6_fresh_resume_exact': True", "'serving_p6_native_sync_pending': True",
                "add_argument('--execute', action='store_true')"):
            self.assertIn(required, text)


if __name__ == '__main__': unittest.main()
