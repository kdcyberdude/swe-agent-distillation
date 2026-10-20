"""The MTP2 profiling entry changes only the native delegate of the tested entry."""
import ast
import inspect
import unittest

import inference_adk_qat_profile_mtp2 as entry
import inference_adk_qat_profile_window as original


class NativeEntry(unittest.TestCase):
    def test_only_native_delegate_differs_from_tested_window_entry(self):
        tree = ast.parse(inspect.getsource(entry.main))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                 and node.func.value.id == 'runpy' and node.func.attr == 'run_module']
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].args[0].value, 'inference_adk_qat_mtp2_fd_adk')
        calls[0].args[0].value = 'inference_adk_qat_fd_run'
        self.assertEqual(ast.dump(tree, include_attributes=False),
                         ast.dump(ast.parse(inspect.getsource(original.main)), include_attributes=False))
        self.assertIs(entry.install, original.install)


if __name__ == '__main__':
    unittest.main()
