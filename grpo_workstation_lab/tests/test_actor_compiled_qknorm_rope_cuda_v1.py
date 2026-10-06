"""Tiny CPU checks for synthetic Q/K RMS + RoPE reference and literal body."""

import ast
import hashlib
import json
from pathlib import Path
import sys
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import actor_compiled_qknorm_rope_cuda_v1 as entry


class PrimitiveTests(unittest.TestCase):
    def test_literal_body_matches_actual_source_AST(self):
        source = json.loads((LAB / 'reports/actor_compiled_QKnorm_RoPE_CPU_source_readout_v1.json').read_text())
        tree = ast.parse(Path(source['cached_source']).read_text())
        bodies = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and 'def triton_red_fused_3(' in node.value:
                try:
                    nested = ast.parse(node.value)
                except SyntaxError:
                    continue
                bodies += [ast.dump(ast.Module(body=f.body, type_ignores=[]), include_attributes=False)
                    for f in ast.walk(nested) if isinstance(f, ast.FunctionDef) and f.name == 'triton_red_fused_3']
        fn = next(f for f in ast.walk(ast.parse((LAB / 'adapters/actor_compiled_qknorm_rope_kernel_v1.py').read_text()))
                  if isinstance(f, ast.FunctionDef))
        body = ast.dump(ast.Module(body=fn.body, type_ignores=[]), include_attributes=False)
        self.assertTrue(bodies and all(value == body for value in bodies))
        self.assertEqual(hashlib.sha256(body.encode()).hexdigest(), '3237e19195bddd26f109713053310dd4c53ba12f1e5af733d7a37a8f796c3692')

    def test_tiny_analytic_rotation_and_factory8_reference(self):
        import torch
        from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm, apply_rotary_pos_emb
        torch.manual_seed(31)
        value = torch.randn(3, 2, 256, dtype=torch.bfloat16)
        weight = torch.randn(256, dtype=torch.bfloat16)
        angles = torch.randn(3, 1, 128)
        cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(torch.bfloat16)
        sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(torch.bfloat16)
        raw = value.float()*torch.rsqrt(value.float().square().sum(-1, keepdim=True)/256+1e-6)*weight.float()
        a, b = raw[..., :128], raw[..., 128:]
        c, s = cos.float()[..., :128], sin.float()[..., :128]
        expected = torch.cat((a*c-b*s, b*c+a*s), dim=-1).to(torch.bfloat16)
        self.assertTrue(torch.equal(entry.single_round(value, weight, cos, sin), expected))
        norm = Gemma4RMSNorm(256).to(torch.bfloat16)
        with torch.no_grad():
            norm.weight.copy_(weight)
        reference = apply_rotary_pos_emb(norm(value)[None], cos[:, 0][None], sin[:, 0][None], unsqueeze_dim=2)[0]
        self.assertTrue(torch.equal(entry.factory8_eager(value, weight, cos, sin), reference))
        self.assertTrue(torch.equal(entry.single_round(value, None),
            (value.float()*torch.rsqrt(value.float().square().mean(-1, keepdim=True)+1e-6)).to(torch.bfloat16)))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
