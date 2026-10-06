from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
import gemma_tiled_efficient_training_v4 as original
import gemma_tiled_efficient_training_v5 as candidate


class BlockBackwardTests(unittest.TestCase):
    def test_full_query_blocks_and_grouped_KV_gradients(self):
        torch.set_num_threads(2)
        for dtype in (torch.float32,torch.bfloat16):
            for kv_heads,window in ((4,None),(16,7)):
                with self.subTest(dtype=dtype,kv_heads=kv_heads):
                    module = SimpleNamespace(sliding_window=window,num_key_value_groups=32//kv_heads,is_causal=True)
                    q = torch.randn(1,32,35,8,dtype=dtype,requires_grad=True)
                    k = torch.randn(1,kv_heads,35,8,dtype=dtype,requires_grad=True)
                    v = torch.randn_like(k,requires_grad=True)
                    dy = torch.randn(1,35,32,8,dtype=dtype)
                    # Exercise five overlapping query blocks including the tail.
                    scope = original.tiled_attention_forward.__globals__['prior']
                    with patch.object(original,'sdpa_kernel',side_effect=lambda **kw:nullcontext()), \
                         patch.object(scope,'QUERY_CHUNK',8),patch.object(candidate,'QUERY_CHUNK',8):
                        expected,_ = original.tiled_attention_forward(module,q,k,v,original.TrainingMask(35,window),scaling=8**-.5,is_causal=True)
                        gradients = torch.autograd.grad(expected,(q,k,v),dy)
                        actual = checkpoint(lambda a,b,c:candidate.tiled_attention_forward(module,a,b,c,
                            candidate.TrainingMask(35,window),scaling=8**-.5,is_causal=True)[0],q,k,v,use_reentrant=False)
                        actual_gradients = torch.autograd.grad(actual,(q,k,v),dy)
                    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                    for left,right in zip(actual_gradients,gradients):
                        torch.testing.assert_close(left,right,rtol=3e-5,atol=3e-6)
        self.assertFalse(torch.cuda.is_initialized())

    def test_existing_invalid_mask_rejected(self):
        q = torch.randn(1,32,5,8)
        k = torch.randn(1,4,5,8)
        module = SimpleNamespace(sliding_window=None,num_key_value_groups=8,is_causal=True)
        with self.assertRaises(ValueError):
            candidate.tiled_attention_forward(module,q,k,k,None,is_causal=True)


if __name__ == '__main__':
    unittest.main()
