"""Small CPU layout/source/math guards; no actor/model/runtime witness earned."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from e2b_layer0_attention_inputs_v1 import logical_cache, ROOT


class AttentionTests(unittest.TestCase):
    def test_actual_logical_cache_map_noncontiguous_and_latest_vector_negative(self):
        backing = torch.zeros(4, 32, 1, 512, dtype=torch.bfloat16)
        cache = backing.transpose(1, 2)
        blocks = torch.tensor([[3, 1, 0, 2]])
        for i in range(122):
            cache[blocks[0, i // 32], 0, i % 32, :256] = i
            cache[blocks[0, i // 32], 0, i % 32, 256:] = -i
        meta = SimpleNamespace(seq_lens=torch.tensor([122]), query_start_loc=torch.tensor([0, 1]),
            num_actual_tokens=1, max_query_len=1, causal=True, block_table=blocks)
        key = torch.full((1, 1, 256), 121, dtype=torch.bfloat16); value = -key
        k, v, actual_blocks = logical_cache(cache, meta, key, value)
        self.assertTrue(torch.equal(k[:, 0, 0], torch.arange(122).to(torch.bfloat16)))
        self.assertTrue(torch.equal(v[:, 0, 0], -torch.arange(122).to(torch.bfloat16)))
        self.assertEqual(actual_blocks, [int(blocks[0, i // 32]) for i in range(122)])
        for name, bad in [('causal', False), ('max_query_len', 2)]:
            before = getattr(meta, name); setattr(meta, name, bad)
            with self.assertRaises(ValueError): logical_cache(cache, meta, key, value)
            setattr(meta, name, before)
        with self.assertRaises(ValueError): logical_cache(cache, meta, key + 1, value)

    def test_installed_opaque_op_calls_impl_once_after_cache_update(self):
        source = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py'
        tree = ast.parse(source.read_text())
        forward = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'unified_attention_with_output')
        calls = [n for n in ast.walk(forward) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and ast.unparse(n.func) == 'self.impl.forward']
        self.assertEqual(len(calls), 1)
        self.assertEqual([ast.unparse(n) for n in calls[0].args], ['self', 'query', 'key', 'value', 'kv_cache', 'attn_metadata'])
        self.assertIn('output', [n.arg for n in calls[0].keywords])
        self.assertIn('kv_cache_dummy_dep', [a.arg for a in forward.args.args])

    def test_native_same_input_eager_uniform_GQA_known_mean(self):
        from transformers.models.gemma4.modeling_gemma4 import eager_attention_forward
        q = torch.zeros(1, 8, 1, 256, dtype=torch.bfloat16)
        k = torch.zeros(1, 1, 2, 256, dtype=torch.bfloat16)
        v = torch.stack([torch.ones(256), torch.ones(256) * 3]).to(torch.bfloat16).reshape(1, 1, 2, 256)
        out, p = eager_attention_forward(SimpleNamespace(num_key_value_groups=8, head_dim=256, training=False),
            q, k, v, None, scaling=1., dropout=0.)
        self.assertTrue(torch.equal(out, torch.full_like(out, 2)))
        self.assertTrue(torch.equal(p, torch.full_like(p, .5)))
        self.assertEqual(tuple(out.shape), (1, 1, 8, 256))


if __name__ == '__main__': unittest.main()
