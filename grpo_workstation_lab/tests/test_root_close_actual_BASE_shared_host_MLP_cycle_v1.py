"""Focused AST/default/early-owner checks; never invoke a resource operation."""
import ast
import contextlib
import copy
import importlib.util
import io
from pathlib import Path
import types
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / 'orchestration/root_close_actual_BASE_shared_host_MLP_cycle_v1.py'
spec = importlib.util.spec_from_file_location('thin_MLP_closure', PATH)
c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)


class CPU(unittest.TestCase):
    def test_exact_inverse_AST_preserves_core(self):
        expected = ast.parse(c.CORE.read_text())
        expected.body = [node for node in expected.body if not (isinstance(node, ast.If)
            and ast.unparse(node.test) == "__name__ == '__main__'")]
        actual = copy.deepcopy(c.prepared_tree()); reverse = {v: k for k, v in c.REPLACEMENTS.items()}
        for node in ast.walk(actual):
            if isinstance(node, ast.Constant) and node.value in reverse: node.value = reverse[node.value]
        self.assertEqual(ast.dump(actual, include_attributes=False), ast.dump(expected, include_attributes=False))

    def test_default_has_no_core_execution_or_launch_reads(self):
        real_read = Path.read_bytes
        def limited_read(path):
            self.assertEqual(path, c.CORE)
            return real_read(path)
        with patch.object(Path, 'read_bytes', limited_read), patch('builtins.exec', side_effect=AssertionError('no core execution')), contextlib.redirect_stdout(io.StringIO()):
            result = c.main()
        self.assertEqual(result['runtime_actions'], 0)
        self.assertFalse(result['closure_or_qualification_claimed'])

    def test_fixed_owner_rejects_before_Ops(self):
        tree = c.prepared_tree()
        tree.body = [node for node in tree.body if not (isinstance(node, ast.Import)
            and any(alias.name == 'qatservicev90_eval_parent_support_v1' for alias in node.names))]
        ns = {'__file__': str(PATH), 'owned': types.SimpleNamespace(Ops=lambda: (_ for _ in ()).throw(AssertionError('resource boundary')))}
        exec(compile(tree, str(PATH), 'exec'), ns)
        owner = dict(zip(('main_pid', 'main_start_ticks', 'invocation_id'), c.OWNER))
        for key in owner:
            bad = {**owner, key: 'wrong' if key == 'invocation_id' else -1}
            ns['load'] = lambda path, row=bad: row if path.name == 'parent_owned_v1.json' else {}
            with self.assertRaisesRegex(RuntimeError, 'Exact original shared-host owner required'): ns['main']()


if __name__ == '__main__': unittest.main()
