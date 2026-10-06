"""Inspect source only; never import or execute the P5 fresh closure helper."""
import ast
import hashlib
import json
import os
from pathlib import Path
import unittest

LAB = Path(__file__).resolve().parents[1]
TEMPLATE = LAB / 'reports/root_original_UPDATE5_P5_unexecuted_source_templates_v1.json'
SOURCE = LAB / 'orchestration/root_close_actual_P5_fresh_restore_v1.py'
OWNER = LAB / 'experiments/RESUMNATIVEK6RESTOREV6P5/parent_owned_v1.json'
MANIFEST = OWNER.with_name('manifest.json')
UPDATE = LAB / 'experiments/RESUMNATIVEK6UPDATE5/root_actual_complete_update_export_v1.json'
VALUES = {'PENDING_ACTUAL_P5_PID': 695481, 'PENDING_ACTUAL_P5_START': 8435714,
    'PENDING_ACTUAL_P5_INVOCATION': '32680d9d89d9433b97c24ade46a45d2b',
    'PENDING_ACTUAL_P5_ADAPTER_SHA': '0afde901cc9ac80a487298d2ba77b5ab3f568f5fb9546b54f060bdaf895aa1ed'}


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.original = ast.parse(json.loads(TEMPLATE.read_text())['P5_restore_source_TEMPLATE_DO_NOT_EXECUTE'])
        self.actual = ast.parse(SOURCE.read_text())

    def test_actual_saved_owner_export_and_template_exact_hashes(self):
        for path, digest in ((TEMPLATE, 'a7f13e224438051125fd6bc430cf856b6518d6d06ffed211af6aba5dea0f9677'),
                (OWNER, 'd53924ded4005dbd617cb7925931fd2e8514cc2cd2a921228e9b2373f83453e3'),
                (MANIFEST, '660546aa2ba99184f4c31c2e5a12a134bcff947bf752684d4407f20efd4a1729'),
                (UPDATE, 'ea3ea663e64bd93efed317f0251cdc126b01faa260f9bfa557700da7856d58c8')):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        owner, manifest, update = (json.loads(p.read_text()) for p in (OWNER, MANIFEST, UPDATE))
        self.assertEqual((owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']), tuple(list(VALUES.values())[:3]))
        self.assertEqual(manifest['id'], 'RESUMNATIVEK6RESTOREV6P5')
        self.assertEqual(owner['unit'], manifest['unit'])
        self.assertIn(str(LAB / 'adapters/resum_native_K6_restore_only_v2.py'), owner['cmdline'])
        self.assertEqual(update['adapter_tensor_sha256'], VALUES['PENDING_ACTUAL_P5_ADAPTER_SHA'])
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
        for key, value in (('main_pid', 695482), ('main_start_ticks', 8435715), ('invocation_id', 'wrong')):
            self.assertTrue(eval(predicate, {}, {'owner': {**owner, key: value}}))
        text = SOURCE.read_text()
        for required in ("row['updates_completed_unchanged'] == 5", "row['optimizer_steps'] == 0",
                "row['input_tokens'] == 1597", "row['sampled_actions'] == len(row['sampled_action_scores']) == 295",
                "row['CPU_CUDA_RNG_exact'] is True", "row['exported_vs_restored_scores_exact'] is True",
                "set(row['optimizer_state']['optimizer_step_values']) == {5.0}",
                "'all6_fresh_resume_exact': True", "'serving_p5_native_sync_pending': True",
                "add_argument('--execute', action='store_true')"):
            self.assertIn(required, text)


if __name__ == '__main__': unittest.main()
