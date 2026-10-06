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
import gemma_tiled_efficient_training_v7 as original
import gemma_tiled_efficient_training_v8 as candidate
import qat_bf16_recomputed_policy_v9 as factory
from qat_train import BASE


class ReleasedInputControls(unittest.TestCase):
    def test_outputs_and_all_gradients_match_attention7_exactly(self):
        torch.set_num_threads(2)
        self.assertIs(candidate._ReleasedInputsBackward.forward, original._CPUAccumulatedBackward.forward)
        self.assertEqual(candidate.BACKWARD_QUERY_HEAD_CHUNK, original.BACKWARD_QUERY_HEAD_CHUNK)
        generator = torch.Generator().manual_seed(12)
        for dtype in (torch.float32, torch.bfloat16):
            for heads, kv_heads, window in ((32, 4, None), (32, 16, 7)):
                with self.subTest(dtype=dtype, kv_heads=kv_heads):
                    module = SimpleNamespace(sliding_window=window, num_key_value_groups=heads//kv_heads, is_causal=True)
                    q = torch.randn(1, 35, heads, 8, dtype=dtype, generator=generator).transpose(1, 2).requires_grad_()
                    k = torch.randn(1, 35, kv_heads, 8, dtype=dtype, generator=generator).transpose(1, 2).requires_grad_()
                    v = torch.randn_like(k, requires_grad=True)
                    dy = torch.randn(1, 35, heads, 8, dtype=dtype, generator=generator)
                    with patch.object(original.kernel, 'sdpa_kernel', side_effect=lambda **kw: nullcontext()), \
                            patch.object(streamed, 'QUERY_CHUNK', 8), \
                            patch.object(original, 'QUERY_CHUNK', 8), patch.object(candidate, 'QUERY_CHUNK', 8):
                        expected = original.tiled_attention_forward(module, q, k, v,
                            original.TrainingMask(35, window), scaling=8**-.5, is_causal=True)[0]
                        expected_gradients = torch.autograd.grad(expected, (q, k, v), dy)
                        actual = checkpoint(lambda a, b, c: candidate.tiled_attention_forward(module, a, b, c,
                            candidate.TrainingMask(35, window), scaling=8**-.5, is_causal=True)[0],
                            q, k, v, use_reentrant=False)
                        gradients = torch.autograd.grad(actual, (q, k, v), dy)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    for left, right in zip(gradients, expected_gradients):
                        torch.testing.assert_close(left, right, rtol=0, atol=0)
        self.assertFalse(torch.cuda.is_initialized())

    def test_unpacked_input_storage_is_released_before_return_transfer(self):
        q = torch.randn(1, 8, 11, 8, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, 1, 11, 8, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        originals = {tensor.data_ptr(): name for name, tensor in [('q', q), ('k', k), ('v', v)]}
        unpacked, observed = {}, []

        def pack(tensor):
            return originals.get(tensor.data_ptr()), tensor.detach().clone()

        def unpack(packed):
            name, tensor = packed
            value = tensor.clone()
            if name is not None:
                unpacked[name] = StorageWeakRef(value.untyped_storage())
            return value

        transfer = candidate._return_gradients

        def verify_then_transfer(*args):
            self.assertEqual(set(unpacked), {'q', 'k', 'v'})
            self.assertTrue(all(storage.expired() for storage in unpacked.values()))
            self.assertTrue(all(value.device.type == 'cpu' for value in args[:3]))
            self.assertEqual(args[1].dtype, torch.float32)
            self.assertEqual(args[2].dtype, torch.float32)
            observed.append(True)
            return transfer(*args)

        module = SimpleNamespace(sliding_window=None, num_key_value_groups=8, is_causal=True)
        with patch.object(original.kernel, 'sdpa_kernel', side_effect=lambda **kw: nullcontext()), \
                patch.object(streamed, 'QUERY_CHUNK', 8), patch.object(candidate, 'QUERY_CHUNK', 8), \
                patch.object(candidate, '_return_gradients', side_effect=verify_then_transfer), \
                torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            output = candidate.tiled_attention_forward(module, q, k, v,
                candidate.TrainingMask(11, None), scaling=8**-.5, is_causal=True)[0]
            output.float().sum().backward()
        self.assertEqual(observed, [True])
        self.assertFalse(torch.cuda.is_initialized())

    def test_factory_only_changes_attention_binding(self):
        original_policy = factory.previous.make_policy(BASE)
        policy = factory.make_policy(BASE)
        self.assertEqual(list(policy.state_dict()), list(original_policy.state_dict()))
        self.assertEqual(policy.config._attn_implementation, candidate.NAME)
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        self.assertIs(factory.init_policy, factory.previous.init_policy)
        self.assertTrue(all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters()))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
