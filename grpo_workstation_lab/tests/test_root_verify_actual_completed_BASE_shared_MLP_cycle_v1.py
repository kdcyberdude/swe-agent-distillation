"""Focused source/default/cache metadata tests; no original raw verification."""
import ast
import contextlib
import copy
import importlib.util
import io
from pathlib import Path
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / 'orchestration/root_verify_actual_completed_BASE_shared_MLP_cycle_v1.py'
spec = importlib.util.spec_from_file_location('closed_MLP_verifier', PATH)
c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)


def require(ok, message):
    if not ok: raise ValueError(message)


class CPU(unittest.TestCase):
    def test_inverse_AST_preserves_all_original_predicates(self):
        expected = ast.parse(c.CORE.read_text())
        expected.body = [node for node in expected.body if not (isinstance(node, ast.If)
            and ast.unparse(node.test) == "__name__ == '__main__'")]
        original_fixed = next(node for node in expected.body if isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0]) == 'FIXED')
        actual = c.prepared_tree(); reverse_imports = {v: k for k, v in c.IMPORTS.items()}
        reverse_values = {v: k for k, v in c.REPLACEMENTS.items()}
        for node in ast.walk(actual):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in reverse_imports: alias.name = reverse_imports[alias.name]
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'FIXED':
                node.value = copy.deepcopy(original_fixed.value)
            if isinstance(node, ast.Constant) and type(node.value) is str and node.value in reverse_values:
                node.value = reverse_values[node.value]
            if isinstance(node, ast.BinOp) and ast.unparse(node) == "G / 'reports/" + c.OBSERVATION.name + "'":
                node.left = ast.Name(id='A', ctx=ast.Load()); node.right = ast.Constant('root_actual_live_resource_samples_v1.jsonl')
        verify = next(node for node in actual.body if isinstance(node, ast.FunctionDef) and node.name == 'verify')
        verify.body = [node for node in verify.body if ast.unparse(node) not in (
            "require_MLP_cache(rows['update'], require)", 'remember(CORE, pins)')]
        result = verify.body[-1].value
        self.assertEqual(result.keys.pop().value, 'actual_MLP_dense_cache_profiles'); result.values.pop()
        self.assertEqual(ast.dump(actual, include_attributes=False), ast.dump(expected, include_attributes=False))

    def test_default_reads_only_small_original_source_and_never_executes(self):
        real_read = Path.read_bytes
        def read_source(path):
            self.assertEqual(path, c.CORE); return real_read(path)
        with patch.object(Path, 'read_bytes', read_source), \
                patch('builtins.exec', side_effect=AssertionError('no original execution')), \
                patch.object(c, 'execute', side_effect=AssertionError('no raw verifier')), \
                contextlib.redirect_stdout(io.StringIO()):
            row = c.main([])
        self.assertEqual(row['actual_receipt_pin_count'], 8)
        self.assertEqual(row['runtime_actions'], 0); self.assertFalse(row['qualification_claimed'])

    def test_cache_empty_alias_cap_and_actual_counter_refusal(self):
        row = {'backward': {'MLP_dense_cache_empty_before_step': True,
            'MLP_norm_alias_restored_before_step': True, 'MLP_dense_cache_profile': {
                'cap_bytes': c.CAP, 'retained_bytes': 0, 'entries': 0, 'active_layer': None,
                'active_device': None, 'peak_retained_bytes': c.CAP,
                'copy_calls': 4320, 'copied_operand_bytes': 998831554560,
                'hits': 16920, 'layer_changes': 0, 'clear_calls': 69864}}}
        rows = {str(rank): copy.deepcopy(row) for rank in range(6)}
        c.require_MLP_cache(rows, require)
        for name, value in (('retained_bytes', 1), ('cap_bytes', c.CAP + 1),
                ('peak_retained_bytes', c.CAP + 1), ('copy_calls', True), ('hits', -1), ('active_layer', 5)):
            bad = copy.deepcopy(rows); bad['0']['backward']['MLP_dense_cache_profile'][name] = value
            with self.assertRaises(ValueError): c.require_MLP_cache(bad, require)
        for name in ('MLP_dense_cache_empty_before_step', 'MLP_norm_alias_restored_before_step'):
            bad = copy.deepcopy(rows); bad['0']['backward'][name] = False
            with self.assertRaises(ValueError): c.require_MLP_cache(bad, require)


if __name__ == '__main__': unittest.main()
