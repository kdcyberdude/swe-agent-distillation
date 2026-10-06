import ast
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
import actor_compiled_gelu_cuda_v1 as candidate

NAME = 'triton_poi_fused_gelu_mul_slice_1'
SERVICE = ROOT / ('grpo_workstation_lab/experiments/QATSERVICEV92/cache/vllm/torch_compile_cache/'
    'torch_aot_compile/e7849aff57fb1f6a8a42d85bf1815a677bf9a9a174ee90deefd6120c09344fa4/'
    'inductor_cache/zl/czly5wnqfoh5rhtnnhceomqnyydrwwdnk2czfhwu3qceyljrc4dv.py')
NAT17 = ROOT / ('grpo_workstation_lab/experiments/VLLM30V2NATURAL17/cache/vllm/torch_compile_cache/'
    'torch_aot_compile/7fb4a877b82c829aa5cc9395af2950b905460a150dd5474bd7bf50b6949f6f51/'
    'inductor_cache/3n/c3naifi2petds5qqf2p6k37u6ehhdkv2uxoxzaymhthxs3homeu3.py')


def extract(path, embedded):
    parsed = ast.parse(path.read_text())
    modules = [parsed]
    if embedded:
        modules = []
        for node in ast.walk(parsed):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and f'def {NAME}(' in node.value:
                try:
                    modules.append(ast.parse(node.value))
                except SyntaxError:
                    pass
    for module in modules:
        for node in module.body:
            if isinstance(node, ast.FunctionDef) and node.name == NAME:
                node.decorator_list = []
                return node
    raise AssertionError('Exact compiled kernel function missing')


class CompiledArithmeticChecks(unittest.TestCase):
    def test_kernel_body_exact_actual_service_and_NAT17(self):
        new = extract(ROOT / 'grpo_workstation_lab/adapters/actor_compiled_gelu_kernel_v1.py', False)
        for old in (SERVICE, NAT17):
            self.assertEqual(ast.dump(new), ast.dump(extract(old, True)))
        text = ast.unparse(new)
        self.assertIn('tmp15 = tmp14.to(tl.float32)', text)
        self.assertNotIn('tl.bfloat16', text)
        self.assertFalse(torch.cuda.is_initialized())

    def test_gate_and_comparison_without_CUDA(self):
        self.assertIs(candidate.gate.__globals__['require_lease'], candidate.previous.loader.require_loader_scope)
        self.assertEqual(candidate.gate.__globals__['IDENT'], candidate.IDENT)
        x = torch.tensor([1., 2.], dtype=torch.bfloat16)
        y = torch.tensor([1., 3.], dtype=torch.bfloat16)
        self.assertTrue(candidate.compare(x, x)['exact_equal'])
        self.assertEqual(candidate.compare(x, y)['changed_values'], 1)
        self.assertEqual(candidate.compare(x, y)['max_abs'], 1.)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
