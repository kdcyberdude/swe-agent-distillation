"""Exercise the actual compiler-command function without Torch/CUDA imports."""
import ast
import os
from types import SimpleNamespace as NS
import unittest
from runtime_v33 import PYTHON, runtime_sources
from test_policy import fixtures


def compiler(source):
    names = {'_detect_cxx_standard', '_spec_decode_enabled', 'get_compile_command'}
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = dict(os=os, subprocess=NS(run=lambda *a, **k: NS(returncode=0)), torch=NS(__file__='/torch/__init__.py'))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'actual_compile_command', 'exec'), namespace)
    return namespace['get_compile_command']


def command(function, enabled=False):
    keys = ('step', 'tokens', 'input_tokens', 'output_tokens', 'num_new_tokens', 'prompt_lengths', 'qo_indptr_buffer',
        'paged_kv_indptr_buffer_0', 'paged_kv_indices_buffer_0', 'paged_kv_last_page_len_buffer_0', 'paged_kv_indices_snapshot_0')
    runtime = NS(mode='onepass', max_num_batched_requests=1, max_num_batched_tokens=1, max_tokens_per_request=1,
        max_num_pages=1024, max_seq_length=32768, kv_groups=[None], meta_tensors=dict.fromkeys(keys), spec_decode_config=None,
        _gemma4_compiled_gelu=enabled)
    return function(runtime, 120, '/usr/local/cuda/bin/nvcc', '/work/graph.cu', '/python/include', '/mirage', '/mirage/include',
        '/mirage/deps', '', '', '', '', '/work/graph.so', True, False,
        num_workers=4, num_local_schedulers=4, num_remote_schedulers=0, use_cutlass_kernel=False, test_mode=False)


class Tests(unittest.TestCase):
    def test_actual_compiler_only_removes_fast_math_when_mode10_enabled(self):
        old, new = runtime_sources()
        original = command(compiler(old[PYTHON]))
        self.assertIn('-use_fast_math', original)
        self.assertEqual(command(compiler(new[PYTHON])), original)
        self.assertEqual(command(compiler(new[PYTHON]), True), [a for a in original if a != '-use_fast_math'])

    def test_mode10_sets_policy_only_after_valid_dimensions(self):
        _, new = runtime_sources()
        method = next(n for n in ast.walk(ast.parse(new[PYTHON])) if isinstance(n, ast.FunctionDef) and n.name == 'gemma4_elementwise_layer')
        cls = ast.ClassDef(name='Methods', bases=[], keywords=[], body=[method], decorator_list=[])
        namespace = dict(TBGraph=fixtures.TB, CyTBGraph=lambda *a: a, bfloat16='bf16', float32='fp32', int64='i64')
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), 'actual_mode10', 'exec'), namespace)
        def obj():
            result = namespace['Methods'](); result.target_cc = 120; result.kn_graph = fixtures.Graph(); return result
        invalid = obj()
        with self.assertRaises(ValueError): invalid.gemma4_elementwise_layer(10, fixtures.Tensor((1, 6144)), fixtures.Tensor((1, 6144)))
        self.assertFalse(hasattr(invalid, '_gemma4_compiled_gelu')); self.assertEqual(invalid.kn_graph.calls, [])
        original = obj(); original.gemma4_elementwise_layer(6, fixtures.Tensor((1, 12288)), fixtures.Tensor((1, 6144)))
        self.assertFalse(hasattr(original, '_gemma4_compiled_gelu'))
        actual = obj(); actual.gemma4_elementwise_layer(10, fixtures.Tensor((1, 12288)), fixtures.Tensor((1, 6144)))
        self.assertTrue(actual._gemma4_compiled_gelu)


if __name__ == '__main__': unittest.main()
