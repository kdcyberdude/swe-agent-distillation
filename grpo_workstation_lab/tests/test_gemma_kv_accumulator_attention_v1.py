from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import gemma_tiled_efficient_training_v6 as streamed
import gemma_tiled_efficient_training_v8 as baseline
import gemma_kv_accumulator_attention_v1 as candidate


class KVAccumulatorTests(unittest.TestCase):
    def test_forward_and_gradients_match_with_checkpoint_and_partial_tiles(self):
        torch.set_num_threads(2)
        generator = torch.Generator().manual_seed(17)
        self.assertIs(candidate._KVAccumulatedBackward.forward, baseline._ReleasedInputsBackward.forward)
        for dtype in (torch.float32, torch.bfloat16):
            for kv_heads, window, dim in ((4, None, 512), (16, 7, 256)):
                with self.subTest(dtype=dtype, kv_heads=kv_heads, dim=dim):
                    module = SimpleNamespace(sliding_window=window, num_key_value_groups=32//kv_heads, is_causal=True)
                    q = torch.randn(1, 35, 32, dim, dtype=dtype, generator=generator).transpose(1, 2).requires_grad_()
                    k = torch.randn(1, 35, kv_heads, dim, dtype=dtype, generator=generator).transpose(1, 2).requires_grad_()
                    v = torch.randn_like(k, requires_grad=True)
                    dy = torch.randn(1, 35, 32, dim, dtype=dtype, generator=generator)
                    with patch.object(baseline.kernel, 'sdpa_kernel', side_effect=lambda **kw: nullcontext()), \
                            patch.object(streamed, 'QUERY_CHUNK', 8), \
                            patch.object(baseline, 'QUERY_CHUNK', 8), patch.object(candidate, 'QUERY_CHUNK', 8):
                        expected = baseline.tiled_attention_forward(module, q, k, v,
                            baseline.TrainingMask(35, window), scaling=dim**-.5, is_causal=True)[0]
                        expected_gradients = torch.autograd.grad(expected, (q, k, v), dy)
                        actual = checkpoint(lambda a, b, c: candidate.tiled_attention_forward(module, a, b, c,
                            candidate.TrainingMask(35, window), scaling=dim**-.5, is_causal=True)[0],
                            q, k, v, use_reentrant=False)
                        gradients = torch.autograd.grad(actual, (q, k, v), dy)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    for left, right in zip(gradients, expected_gradients):
                        torch.testing.assert_close(left, right, rtol=0, atol=0)
                    readout = candidate.backward_readout()
                    self.assertEqual(readout['kv_flush_bytes'], (k.numel()+v.numel())*4)
                    self.assertEqual(readout['mode'], 'kv_block_accumulation')
        self.assertFalse(torch.cuda.is_initialized())

    def test_memory_guard_and_attention8_fallback(self):
        q = SimpleNamespace(shape=(1, 32, 32768, 512))
        k = SimpleNamespace(shape=(1, 4, 32768, 512))
        needed = candidate.accumulator_bytes(q, k, k)
        self.assertEqual(needed, 128*1024**2)
        with patch.object(torch.cuda, 'mem_get_info', return_value=(needed+candidate.GPU_RESERVE_BYTES-1, 10**10)):
            self.assertFalse(candidate.can_accumulate(torch.device('cuda:0'), needed))
        with patch.object(torch.cuda, 'mem_get_info', return_value=(needed+candidate.GPU_RESERVE_BYTES, 10**10)):
            self.assertTrue(candidate.can_accumulate(torch.device('cuda:0'), needed))
        with patch.object(torch.cuda, 'mem_get_info') as query:
            self.assertFalse(candidate.can_accumulate(torch.device('cuda:0'), needed+1))
            query.assert_not_called()
        q = torch.randn(1, 8, 11, 8, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, 1, 11, 8, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        module = SimpleNamespace(sliding_window=None, num_key_value_groups=8, is_causal=True)
        with patch.object(baseline.kernel, 'sdpa_kernel', side_effect=lambda **kw: nullcontext()):
            expected = baseline.tiled_attention_forward(module, q, k, v,
                baseline.TrainingMask(11, None), scaling=8**-.5, is_causal=True)[0]
            expected_gradients = torch.autograd.grad(expected.float().sum(), (q,k,v))
            with patch.object(candidate, 'can_accumulate', return_value=False):
                actual = candidate.tiled_attention_forward(module, q, k, v,
                    candidate.TrainingMask(11, None), scaling=8**-.5, is_causal=True)[0]
                gradients = torch.autograd.grad(actual.float().sum(), (q,k,v))
        for left, right in zip(gradients, expected_gradients):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        self.assertEqual(candidate.backward_readout()['mode'], 'attention8_fallback')
        self.assertFalse(torch.cuda.is_initialized())

    def test_unpacked_inputs_released_before_final_transfer(self):
        q = torch.randn(1, 8, 11, 8, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, 1, 11, 8, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        originals = {tensor.data_ptr(): name for name, tensor in [('q',q),('k',k),('v',v)]}
        unpacked, observed = {}, []
        def pack(tensor):
            return originals.get(tensor.data_ptr()), tensor.detach().clone()
        def unpack(packed):
            name, tensor = packed
            value = tensor.clone()
            if name is not None:
                unpacked[name] = StorageWeakRef(value.untyped_storage())
            return value
        transfer = baseline._return_gradients
        def check(*args):
            self.assertEqual(set(unpacked), {'q','k','v'})
            self.assertTrue(all(storage.expired() for storage in unpacked.values()))
            observed.append(True)
            return transfer(*args)
        module = SimpleNamespace(sliding_window=None, num_key_value_groups=8, is_causal=True)
        with patch.object(baseline.kernel, 'sdpa_kernel', side_effect=lambda **kw: nullcontext()), \
                patch.object(baseline, '_return_gradients', side_effect=check), \
                torch.autograd.graph.saved_tensors_hooks(pack,unpack):
            output = candidate.tiled_attention_forward(module, q,k,v,
                candidate.TrainingMask(11,None), scaling=8**-.5, is_causal=True)[0]
            output.float().sum().backward()
        self.assertEqual(observed, [True])


if __name__ == '__main__':
    unittest.main()
