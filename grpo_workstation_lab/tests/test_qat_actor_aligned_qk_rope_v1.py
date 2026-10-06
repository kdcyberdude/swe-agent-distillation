import ast
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.gemma4 import modeling_gemma4 as hf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
import qat_actor_aligned_qk_rope_v1 as candidate
import qat_bf16_recomputed_policy_v11 as factory
import natural17_operation_trace_world3_v1 as controls


def rotate(tensor):
    first, second = tensor.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class QKFusionChecks(unittest.TestCase):
    def test_FP32_analytic_gradient(self):
        generator = torch.Generator().manual_seed(17)
        for dim in (256, 512):
            x = torch.randn(1, 5, 2, dim, generator=generator).requires_grad_()
            weight = torch.randn(dim, generator=generator).requires_grad_()
            angle = torch.randn(1, 5, dim // 2, generator=generator)
            if dim == 512:
                angle[..., 64:] = 0  # Actual global partial.25 angles, full rotate_half.
            cos, sin = torch.cat((angle.cos(), angle.cos()), -1), torch.cat((angle.sin(), angle.sin()), -1)
            g = torch.randn(x.shape, generator=generator)
            y = candidate.one_chunk(x, weight, cos, sin, 1e-6)
            y.backward(g)
            inv = (x.detach().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
            gn = g * cos[:, :, None] - rotate(g * sin[:, :, None])
            gw = gn * weight.detach()
            expected = inv * gw - x.detach() * inv.pow(3) * (gw * x.detach()).sum(-1, keepdim=True) / dim
            expected_weight = (gn * x.detach() * inv).sum((0, 1, 2))
            torch.testing.assert_close(x.grad, expected, rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(weight.grad, expected_weight, rtol=2e-5, atol=2e-6)
        self.assertFalse(torch.cuda.is_initialized())

    def test_BF16_noncontiguous_chunks_tails_nested_checkpoint(self):
        generator = torch.Generator().manual_seed(19)
        for dim in (256, 512):
            x = torch.randn(1, 2, 37, dim, generator=generator).transpose(1, 2).to(torch.bfloat16).requires_grad_()
            ref_x = x.detach().clone().requires_grad_()
            weight = torch.nn.Parameter(torch.randn(dim, generator=generator).to(torch.bfloat16), requires_grad=False)
            norm = SimpleNamespace(weight=weight, eps=1e-6, with_scale=True)
            angle = torch.randn(1, 37, dim // 2, generator=generator)
            if dim == 512:
                angle[..., 64:] = 0
            cos = torch.cat((angle.cos(), angle.cos()), -1).to(torch.bfloat16)
            sin = torch.cat((angle.sin(), angle.sin()), -1).to(torch.bfloat16)
            observed = []
            original = candidate.one_chunk
            def bounded(*args):
                observed.append(args[0].shape[1])
                return original(*args)
            with patch.object(candidate, 'TOKEN_CHUNK', 17), patch.object(candidate, 'one_chunk', bounded):
                actual = checkpoint(lambda v: candidate.fused_qk_norm_rope(v, norm, cos, sin),
                                    x, use_reentrant=False, preserve_rng_state=False)
                expected = original(ref_x, weight, cos, sin, norm.eps)
                self.assertTrue(torch.equal(actual, expected))
                g = torch.randn(actual.shape, generator=generator).to(torch.bfloat16)
                actual.backward(g)
                expected.backward(g)
            self.assertTrue(torch.equal(x.grad, ref_x.grad))
            self.assertEqual(observed[:3], [17, 17, 3])
            self.assertLessEqual(max(observed), 17)
        self.assertFalse(torch.cuda.is_initialized())

    def test_attention_copy_only_two_normalize_rotary_pairs(self):
        parsed = ast.parse(Path(hf.__file__).read_text())
        cls = next(n for n in parsed.body if isinstance(n, ast.ClassDef) and n.name == 'Gemma4TextAttention')
        original = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
        original.name = 'fused_attention_forward'
        def replace(nodes):
            out = []
            for node in nodes:
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                    call = node.value
                    if isinstance(call.func, ast.Attribute) and call.func.attr in ('q_norm', 'k_norm'):
                        norm = call.func.attr
                        state = 'query_states' if norm == 'q_norm' else 'key_states'
                        out.append(ast.parse(f'{state} = fused_qk_norm_rope({state}, self.{norm}, cos, sin)').body[0])
                        continue
                    if isinstance(call.func, ast.Name) and call.func.id == 'apply_rotary_pos_emb':
                        continue
                if isinstance(node, ast.If):
                    node.body, node.orelse = replace(node.body), replace(node.orelse)
                out.append(node)
            return out
        original.body = replace(original.body)
        new = next(n for n in ast.parse(Path(candidate.__file__).read_text()).body
                   if isinstance(n, ast.FunctionDef) and n.name == original.name)
        self.assertEqual(ast.dump(original), ast.dump(new))

    def test_meta_module_parameter_keys_and_forward_bindings(self):
        policy = controls.loader.make_policy(controls.previous.prior.controls.BASE)
        identities = {n: id(p) for n, p in policy.named_parameters()}
        norm_ids = [(id(l.self_attn.q_norm), id(l.self_attn.k_norm)) for l in policy.text_model.layers]
        backend = policy.config._attn_implementation
        candidate.select_actor_aligned_qk_rope(policy)
        self.assertEqual(identities, {n: id(p) for n, p in policy.named_parameters()})
        self.assertEqual(norm_ids, [(id(l.self_attn.q_norm), id(l.self_attn.k_norm)) for l in policy.text_model.layers])
        self.assertEqual(policy.config._attn_implementation, backend)
        self.assertTrue(all(l.self_attn.forward.__func__ is candidate.fused_attention_forward for l in policy.text_model.layers))
        self.assertEqual({l.self_attn.head_dim for l in policy.text_model.layers}, {256, 512})
        self.assertIs(factory.init_policy, factory.previous.init_policy)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
