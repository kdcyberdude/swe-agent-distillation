from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import natural17_o_projection_shape_v1 as candidate


class SelectiveProjectionChecks(unittest.TestCase):
    def test_real_meta_bindings_and_original_lora_rng_order(self):
        (norm, v, vn, o), qshape, scale = candidate.selective_modules()
        self.assertEqual(qshape, (32, 5376))
        self.assertEqual(tuple(v.base_layer.weight.shape), (4096, 5376))
        self.assertEqual(tuple(v.lora_A.weight.shape), qshape)
        self.assertEqual(tuple(o.weight.shape), (5376, 8192))
        self.assertEqual(scale, 5376**.5)
        self.assertFalse(vn.with_scale)
        self.assertIsNone(o.bias)
        policy = candidate.factory.make_policy(candidate.BASE)
        names = [name for name in policy.state_dict() if name.endswith('lora_A.weight')]
        self.assertEqual(names[:2], ['text_model.layers.0.self_attn.q_proj.lora_A.weight',
                                   'text_model.layers.0.self_attn.v_proj.lora_A.weight'])
        self.assertTrue(all(parameter.is_meta and parameter.dtype == torch.bfloat16
                            for module in (norm, v, vn, o) for parameter in module.parameters()))
        self.assertIs(candidate.gate.__globals__['require_lease'], candidate.previous.loader.require_loader_scope)
        self.assertEqual(candidate.gate.__globals__['IDENT'], candidate.IDENT)
        self.assertFalse(torch.cuda.is_initialized())

    def test_causal_row0_matches_masked_attention_and_frozen_linear(self):
        generator = torch.Generator().manual_seed(17)
        values = torch.randn(1, 7, 16, 256, generator=generator).to(torch.bfloat16)
        queries = torch.randn(1, 32, 7, 256, generator=generator)
        keys = torch.randn(1, 16, 7, 256, generator=generator).repeat_interleave(2, dim=1)
        repeated = values.transpose(1, 2).float().repeat_interleave(2, dim=1)
        output = F.scaled_dot_product_attention(queries, keys, repeated, is_causal=True, scale=1.)
        actual = output.transpose(1, 2).to(torch.bfloat16)[:, :1].flatten(2)
        row = candidate.causal_row0(values, 2)
        self.assertTrue(torch.equal(row, actual))
        with self.assertRaises(ValueError):
            candidate.causal_row0(values, 8)
        inputs = row.repeat(1, 19, 1)
        weight = torch.randn(11, 8192, generator=generator).double()
        full = F.linear(inputs.double(), weight)
        mid = F.linear(inputs[:, :13].double(), weight)
        self.assertTrue(torch.equal(full[:, :13], mid))
        self.assertEqual(candidate.compare(full[0, 0], mid[0, 0])['changed_values'], 0)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
