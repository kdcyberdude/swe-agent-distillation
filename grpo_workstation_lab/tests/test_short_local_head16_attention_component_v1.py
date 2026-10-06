"""Bounded CPU source/dispatch/byte/owner checks; no GPU or model loading."""
import ast
import copy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import gemma_short_local_head16_attention_v1 as candidate
import gemma_short_local_head8_attention_v1 as head8
import gemma_tiled_efficient_training_v4 as kernel
import short_local_head16_attention_component_v1 as probe
import launch_short_local_head16_attention_component_parent_v1 as parent


class ShortHead16(unittest.TestCase):
    def setUp(self):
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized()
        self.previous = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True, warn_only=False)
        self.environment = patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'})
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        torch.use_deterministic_algorithms(self.previous[0], warn_only=self.previous[1])
        self.assertFalse(torch.cuda.is_initialized())

    def test_only_outer_head8_to16_AST_with_forward_inner_kernel_identity(self):
        restored = copy.deepcopy(candidate._tree)
        restored.body[0].name = '_local_backward'
        changes = 0
        for node in ast.walk(restored):
            if isinstance(node, ast.Assign) and ast.unparse(node) == 'head_chunk = 16 if ctx.window is not None and groups == 2 else 4':
                node.value.body.value = 8; changes += 1
        self.assertEqual(changes, 1)
        self.assertEqual(ast.dump(restored, include_attributes=False), ast.dump(head8.local._tree, include_attributes=False))
        self.assertIs(candidate._GuardedLocalHead16Backward.forward, head8.local._LocalHead8Backward.forward)
        self.assertIs(candidate.training_mask, head8.training_mask)
        self.assertIs(candidate._scope['kernel'], head8.local._scope['kernel'])
        self.assertEqual(kernel.QUERY_HEAD_CHUNK, 8)

    def test_strict_COMMON_and_direct_original_fallbacks(self):
        marker = object()
        for length, key_length, heads, kv, window, admitted in (
            (8767, 8767, 32, 16, 1024, True), (16384, 16384, 32, 16, 1024, True),
            (16385, 16385, 32, 16, 1024, False), (32768, 32768, 32, 16, 1024, False),
            (33, 32768, 32, 16, 1024, False), (33, 33, 32, 16, None, False), (33, 33, 32, 8, 17, False)):
            query = torch.empty(1, heads, length, 256, device='meta')
            key = torch.empty(1, kv, key_length, 256, device='meta')
            with patch.object(candidate._GuardedLocalHead16Backward, 'apply', return_value=marker) as short, \
                    patch.object(head8.baseline, 'tiled_attention_forward', return_value=(marker, None)) as original:
                self.assertEqual(candidate.tiled_attention_forward(SimpleNamespace(sliding_window=window), query, key, key,
                    'MASK', scaling=.25, is_causal=True, preserved='keyword'), (marker, None))
                self.assertEqual(short.call_count, int(admitted)); self.assertEqual(original.call_count, int(not admitted))
                if not admitted:
                    self.assertEqual(original.call_args.kwargs, {'dropout': 0., 'scaling': .25,
                        'is_causal': True, 'position_bias': None, 'preserved': 'keyword'})
        q = torch.zeros(1, 32, 3, 8, dtype=torch.bfloat16); k = q[:, :16]
        for enabled, warn, workspace in ((False, False, ':4096:8'), (True, True, ':4096:8'), (True, False, ':16:8')):
            torch.use_deterministic_algorithms(enabled, warn_only=warn)
            with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': workspace}):
                with self.assertRaisesRegex(ValueError, 'COMMON'):
                    candidate.tiled_attention_forward(SimpleNamespace(sliding_window=17), q, k, k, None)
                with self.assertRaisesRegex(ValueError, 'COMMON'):
                    candidate._GuardedLocalHead16Backward.backward(None, None)

    def test_small_MATH_raw_bytes_outer_half_inner_unchanged_and_query_tail(self):
        original_attend = kernel._attend
        original_sdpa = torch.nn.functional.scaled_dot_product_attention
        for length, window in ((33, 17), (1025, 17)):
            case = {'length': length, 'query_heads': 32, 'kv_heads': 16, 'dimension': 8, 'window': window}
            inputs, dy = probe.reused.inputs(case, 2026100407)
            results, calls = [], []
            for backend in (head8, candidate):
                outer, inner = [], []
                def attend(q, k, v, start, k_start, local_window, scaling):
                    if torch.is_grad_enabled(): outer.append((q.shape[1], k.shape[1], start, k_start))
                    return original_attend(q, k, v, start, k_start, local_window, scaling)
                def sdpa(q, k, v, **kwargs):
                    if torch.is_grad_enabled(): inner.append((q.shape[1], k.shape[1]))
                    return original_sdpa(q, k, v, **kwargs)
                leaves = [value.detach().requires_grad_() for value in inputs]
                with patch.object(kernel, '_attend', side_effect=attend), \
                        patch.object(kernel, 'sdpa_kernel', side_effect=lambda **kw: sdpa_kernel(backends=[SDPBackend.MATH])), \
                        patch.object(torch.nn.functional, 'scaled_dot_product_attention', side_effect=sdpa), \
                        torch.autograd.graph.save_on_cpu(pin_memory=False):
                    output = backend.tiled_attention_forward(SimpleNamespace(is_causal=True,
                        sliding_window=window, num_key_value_groups=2), *leaves, backend.TrainingMask(length, window), scaling=1.)[0]
                    gradients = torch.autograd.grad(output, leaves, dy)
                results.append((output, *gradients)); calls.append((outer, inner))
            for left, right in zip(*results, strict=True):
                self.assertTrue(torch.isfinite(right).all())
                self.assertTrue(torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))
            self.assertEqual(len(calls[0][0]), 2 * len(calls[1][0]))
            self.assertEqual(len(calls[0][1]), len(calls[1][1]))
            self.assertTrue(all(q == 16 and k == 8 for q, k, _, _ in calls[1][0]))
            self.assertTrue(all(q == 8 for q, _ in calls[1][1]))
            if length == 1025:
                self.assertEqual([row[2:] for row in calls[1][0]], [(1024, 1008)] * 2 + [(0, 0)] * 2)

    def test_exact8767_three_runs_loop_bytes_and_inherited_run_owner_bindings(self):
        self.assertEqual(probe.CONTRACT['execution_order'], ['head8_before', 'head16', 'head8_after'])
        self.assertEqual(probe.CONTRACT['cases'], [{'length': 8767, 'query_heads': 32, 'kv_heads': 16, 'dimension': 256, 'window': 1024}])
        old, new = (probe.loop_model(probe.CONTRACT['cases'][0], size) for size in (8, 16))
        self.assertEqual((old['outer_VJP_calls'], new['outer_VJP_calls']), (36, 18))
        self.assertEqual(old['inner8_kernel_calls'], new['inner8_kernel_calls'])
        self.assertEqual(old['KV_D2H_bytes'], new['KV_D2H_bytes'])
        self.assertEqual(old['KV_D2H_calls'], 2 * new['KV_D2H_calls'])
        source = ast.unparse(probe._run_tree)
        self.assertIn("label.startswith('head8')", source)
        self.assertIn('save_raw(out, case_index, label, outputs)', source)
        self.assertIn('gemma_short_local_head16_attention_v1 as candidate', source)
        self.assertIs(probe.run.__globals__['CONTRACT'], probe.CONTRACT)
        self.assertIs(probe.execution_gate.__globals__['CONTRACT'], probe.CONTRACT)
        with patch.object(probe, 'execution_gate', side_effect=RuntimeError('PRECUDA_OWNER_STOP')):
            with self.assertRaisesRegex(RuntimeError, 'PRECUDA_OWNER_STOP'): probe.run(Path('/missing'))
        self.assertIn('launch_short_local_head16_attention_component_parent_v1 as parent', ast.unparse(probe._gate_tree))

    def test_actual_parent_bounds_child_source_and_wrong_identity_refused(self):
        for gpu in (0, 1, 5):
            manifest = parent.build('SHORTLOCALHEAD16ATTENTIONCPU' + str(gpu), gpu, 29822 + gpu)
            req = manifest['resource_request']
            self.assertEqual(req['host_ram_peak_gib_estimate'] + req['host_ram_reserve_gib'], 8)
            self.assertEqual((req['per_gpu_peak_vram_gib_estimate'], req['cpu_threads'], req['docker_slots'], req['disk_output_quota_gib']), (4, 2, 0, 2))
            self.assertIn('--nproc-per-node=1', manifest['command'])
            self.assertIn('CUBLAS_WORKSPACE_CONFIG=:4096:8', manifest['command'])
            self.assertIn(str(Path(probe.__file__).resolve()), manifest['command'])
            self.assertEqual(manifest['component_contract'], probe.CONTRACT)
            self.assertEqual(manifest['optimizer_steps'], 0); self.assertFalse(manifest['full_model_loaded'])
            for relative, digest in manifest['source_sha256'].items(): self.assertEqual(parent.p.sha(parent.ROOT / relative), digest)
        for args in (('BADID', 0, 29822), ('SHORTLOCALHEAD16ATTENTIONCPU', 6, 29822),
                     ('SHORTLOCALHEAD16ATTENTIONCPU', True, 29822), ('SHORTLOCALHEAD16ATTENTIONCPU', 0, 80)):
            with self.assertRaises(RuntimeError): parent.build(*args)
        self.assertIs(parent.preflight_manifest.__globals__['build'], parent.build)
        self.assertIs(parent.main.__globals__['build'], parent.build)

    def test_fresh_worker_actual_import_and_missing_manifest_refuses_preCUDA(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / 'missing_manifest.json')
            process = subprocess.run([sys.executable, str(Path(probe.__file__).resolve()), '--manifest', missing],
                env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
                     'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn('FileNotFoundError', process.stderr); self.assertIn(missing, process.stderr)
            self.assertNotIn('ModuleNotFoundError', process.stderr)
            self.assertNotIn('CUDA error', process.stderr)

    def test_raw_saved_bytes_hashes_create_only_and_signed_zero(self):
        from safetensors.torch import load_file
        values = tuple(torch.tensor([0., -0., 1.], dtype=torch.bfloat16) for _ in range(4))
        with tempfile.TemporaryDirectory() as directory:
            receipt = probe.save_raw(Path(directory), 0, 'head16', values)
            raw = load_file(receipt['path'])
            self.assertEqual(receipt['sha256'], probe.reused.shared.digest(Path(receipt['path'])))
            for name, value in raw.items():
                self.assertTrue(torch.equal(value.view(torch.uint8), values[0].view(torch.uint8)))
                self.assertEqual(receipt['tensor_sha256'][name], probe.reused.shared.tensor_sha(value))
            with self.assertRaises(FileExistsError): probe.save_raw(Path(directory), 0, 'head16', values)
        self.assertFalse(probe.strict_compare(torch.tensor([0.], dtype=torch.bfloat16), torch.tensor([-0.], dtype=torch.bfloat16))['exact_equal'])


if __name__ == '__main__': unittest.main()
