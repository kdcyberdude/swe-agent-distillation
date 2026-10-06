"""Original arithmetic remains unchanged; one real call and trace namespace bind."""
import ast
import inspect
from pathlib import Path
import sys
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import torch
import literal_first_divergence_learner_v3 as learner
from test_compiled93_first_divergence_observer_v1 import TraceTests
from test_literal_learner_first_divergence_capture_v2 import OptionalModuleTests


class LearnerTests(unittest.TestCase):
    def test_original_policy_math_AST_unchanged_after_removing_trace_glue(self):
        import copy
        tree = copy.deepcopy(learner._tree)
        for node in ast.walk(tree):
            if hasattr(node, 'body') and isinstance(node.body, list):
                node.body = [n for n in node.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                    and isinstance(n.value.func, ast.Name) and n.value.func.id in ('install_trace', 'publish_trace'))]
            if isinstance(node, ast.Try):
                node.finalbody = [n for n in node.finalbody if ast.unparse(n) != 'restore_trace()']
            if isinstance(node, ast.Dict):
                for index, key in enumerate(node.keys):
                    if isinstance(key, ast.Constant) and key.value == 'backbone_forwards':
                        node.values[index] = ast.Constant(2)
            if isinstance(node, ast.Constant) and node.value == 'complete_one_actual_call_literal_first_divergence_v3':
                node.value = 'complete_two_actual_calls_literal_norm_fixed_FP32_attention8'
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith('One historical outlier call with all35 actions'):
                original = ast.parse(inspect.getsource(learner.previous.run))
                node.value = next(n.value for n in ast.walk(original) if isinstance(n, ast.Constant)
                    and isinstance(n.value, str) and n.value.startswith('Concrete historical outlier plus first genuine TRAIN postcompaction call.'))
        self.assertEqual(ast.dump(tree, include_attributes=False),
            ast.dump(ast.parse(inspect.getsource(learner.previous.run)), include_attributes=False))
        self.assertIs(learner._scope['norm_pair_forward'].__code__, learner.previous.norm_pair_forward.__code__)
        self.assertEqual(learner._scope['selected_head_stages'].__globals__['OUT'], learner.OUT)
        self.assertFalse(torch.cuda.is_initialized())

    def test_parent_interpreter_imports_worker_without_Torch_and_retains_pidfd(self):
        import subprocess
        code = "import os,sys; sys.path.insert(0,sys.argv[1]); import literal_first_divergence_learner_v3; assert 'torch' not in sys.modules; assert hasattr(os,'pidfd_open')"
        result = subprocess.run(['/usr/bin/python3', '-c', code, str(LAB / 'adapters')],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_one_genuine_call_and_fresh_hash_preflight(self):
        manifest, config, cases = learner.preflight(LAB / 'configs/literal_first_divergence_learner_v3.json', cpu_only=True)
        self.assertEqual(config['selected_action_tokens'], 35)
        self.assertEqual(len(cases), 1)
        self.assertEqual(len(cases[0]['prompt']), 12109)
        self.assertEqual(len(cases[0]['generated']), 35)
        self.assertEqual(manifest['backbone_forwards'], 1)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
