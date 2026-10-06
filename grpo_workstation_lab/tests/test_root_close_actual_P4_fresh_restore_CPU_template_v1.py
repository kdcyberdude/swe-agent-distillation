"""Fixed source-template checks; no restore metadata or closure actions."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'orchestration'))
import qatservicev90_eval_parent_support_v1 as owned


class P4ClosureTemplateCPU(unittest.TestCase):
    def setUp(self):
        self.packet = json.loads((LAB / 'reports/root_close_actual_P4_fresh_restore_CPU_template_v1.json').read_text())
        self.fixture = {'__P4_MAIN_PID__': '91', '__P4_MAIN_START_TICKS__': '92',
            '__P4_INVOCATION_ID__': 'a' * 32, '__P4_ADAPTER_TENSOR_SHA256__': 'b' * 64}

    def test_fixed_P4_literals_geometry_and_original_core_AST_inverse(self):
        text = self.packet['fixed_thin_successor_source_template']
        for token, value in self.fixture.items():
            self.assertEqual(text.count(token), 1); text = text.replace(token, value)
        scope = {'__name__': 'CPU_fixture_only', '__file__': self.packet['future_fixed_source_path']}
        with patch.object(owned, 'Ops', side_effect=AssertionError('No runtime closure operations')) as ops:
            exec(compile(text, 'CPU_fixture_P4_bound_source', 'exec'), scope)
        ops.assert_not_called()
        self.assertEqual(scope['counts'], {'update_count': 5, 'AdamW_step': 1, 'remaining': 1})
        self.assertEqual(scope['seen'], scope['expected'])
        self.assertEqual(scope['OUT'].name, 'RESUMNATIVEK6RESTOREV6P4')
        self.assertEqual(scope['replacements'][1566], 1590)
        self.assertEqual(scope['replacements'][264], 288)
        geometry = json.loads(Path(self.packet['ROOT_group4_first_original_call_geometry']['path']).read_text())
        self.assertEqual(geometry['input_tokens'], scope['replacements'][1566])
        self.assertEqual(geometry['sampled_actions'], scope['replacements'][264])
        original_path = Path(self.packet['original_fixed_closure_core']['path'])
        self.assertEqual(hashlib.sha256(original_path.read_bytes()).hexdigest(), self.packet['original_fixed_closure_core']['sha256'])
        original, reverted = ast.parse(original_path.read_text()), copy.deepcopy(scope['tree'])
        changed = 0
        for before, after in zip(ast.walk(original), ast.walk(reverted), strict=True):
            self.assertIs(type(before), type(after))
            if isinstance(before, ast.Constant) and before.value != after.value:
                allowed = scope['replacements'].get(before.value)
                self.assertTrue(after.value == allowed or
                    type(before.value) is int and before.value == 2 and before.lineno in (40, 97, 108) and after.value == 4 or
                    type(before.value) is float and before.value == 2.0 and after.value == 4.0 or
                    type(before.value) is int and before.value == 4 and before.lineno == 106 and after.value == 2)
                after.value = before.value; changed += 1
        self.assertEqual(changed, sum(scope['seen'].values()) + sum(scope['counts'].values()))
        self.assertEqual(ast.dump(reverted, include_attributes=False), ast.dump(original, include_attributes=False))

    def test_pending_template_cannot_bind_or_execute_without_exact_actual_fields(self):
        self.assertFalse(self.packet['executable_as_saved'])
        self.assertFalse(self.packet['runtime_authorization'])
        self.assertTrue(all(value is None for value in self.packet['literal_fields_pending'].values()))
        self.assertEqual(set(self.packet['literal_fields_pending']), set(self.fixture))
        self.assertTrue(self.packet['no_dynamic_runtime_owner_or_checksum_parameters'])
        scope = {'__name__': 'CPU_fixture_only', '__file__': self.packet['future_fixed_source_path']}
        with patch.object(owned, 'Ops', side_effect=AssertionError('No runtime closure operations')) as ops, \
                self.assertRaisesRegex(NameError, '__P4_MAIN_PID__'):
            exec(compile(self.packet['fixed_thin_successor_source_template'], 'CPU_fixture_unbound', 'exec'), scope)
        ops.assert_not_called()


if __name__ == '__main__':
    unittest.main()
