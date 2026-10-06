from contextlib import nullcontext
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import torch

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R/'grpo_workstation_lab/adapters'))
import gemma_tiled_efficient_training_v2 as reference
import gemma_tiled_efficient_training_v4 as repaired
import qat_bf16_recomputed_policy_v4 as factory


class ActualHeadLayoutTests(unittest.TestCase):
    def test_actual_global_and_sliding_head_layout_outputs_gradients_and_repeat_bound(self):
        policy = factory.make_policy(factory.prior.prior.BASE)
        layouts = {(layer.self_attn.q_proj.lora_B.out_features // layer.self_attn.head_dim,
                    layer.self_attn.num_key_value_groups, layer.self_attn.head_dim)
                   for layer in policy.text_model.layers}
        self.assertEqual(layouts, {(32, 8, 512), (32, 2, 256)})
        generator = torch.Generator().manual_seed(17)
        for query_heads, groups, head_dim in sorted(layouts):
            kv_heads = query_heads // groups
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(groups=groups, dtype=dtype):
                    q = torch.randn(1, query_heads, 13, 8, generator=generator, dtype=dtype).requires_grad_()
                    k = torch.randn(1, kv_heads, 39, 8, generator=generator).requires_grad_()
                    v = torch.randn_like(k, requires_grad=True)
                    dy = torch.randn_like(q)
                    window = None if groups == 8 else 7
                    seen = []
                    repeat = repaired.repeat_kv
                    def observe(tensor, repetitions):
                        result = repeat(tensor, repetitions)
                        seen.append(result.shape[1])
                        return result
                    with patch.object(reference, 'sdpa_kernel', side_effect=lambda **kw: nullcontext()), \
                         patch.object(repaired, 'sdpa_kernel', side_effect=lambda **kw: nullcontext()), \
                         patch.object(repaired, 'repeat_kv', side_effect=observe):
                        expected = reference._attend(q,k,v,26,0,window,8**-0.5)
                        expected_grads = torch.autograd.grad(expected,(q,k,v),dy)
                        actual = repaired._attend(q,k,v,26,0,window,8**-0.5)
                        actual_grads = torch.autograd.grad(actual,(q,k,v),dy)
                    self.assertEqual(seen, [8]*8)
                    torch.testing.assert_close(actual,expected,rtol=3e-5,atol=3e-6)
                    for left,right in zip(actual_grads,expected_grads):
                        torch.testing.assert_close(left,right,rtol=3e-5,atol=3e-6)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
