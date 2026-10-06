"""Tiny storage-alias and final CPU entry checks; no captured operands."""
import contextlib
import gc
import io
import json
import mmap
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import actual_MLP_dense_cache_BCB_component_v2 as worker
import launch_actual_MLP_dense_cache_BCB_parent_v3 as parent


class Peer(unittest.TestCase):
    def test_detached_slice_keeps_original_live_export_until_alias_dies(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tiny.bf16'; path.write_bytes(bytes(16))
            receipt = {'copied_operands': {'mlp.gate_proj.weight': {'path': str(path),
                'sha256': worker.shared.digest(path), 'bytes': 16, 'descriptor': {'shape': [2, 4]}}}}
            mappings = []; original = mmap.mmap
            def record(*args, **kwargs):
                result = original(*args, **kwargs); mappings.append(result); return result
            with patch.object(worker.mmap, 'mmap', side_effect=record):
                with self.assertRaisesRegex(RuntimeError, 'refuse unmap'):
                    with worker.mapped_dense(receipt) as dense:
                        alias = dense['gate_proj'].detach()[1:]
            self.assertFalse(mappings[0].closed)
            self.assertTrue(torch.equal(alias, torch.zeros(1, 4, dtype=torch.bfloat16)))
            del alias; gc.collect(); mappings[0].close(); self.assertTrue(mappings[0].closed)
        self.assertFalse(torch.cuda.is_initialized())

    def test_final_real_default_main_reaches_dry_without_resource_calls(self):
        output = io.StringIO()
        with patch.object(sys, 'argv', ['peer_CPU_dry']), patch.dict(parent.main.__globals__,
                live_preflight=lambda _: self.fail('Unexpected live preflight')), contextlib.redirect_stdout(output):
            parent.main()
        result = json.loads(output.getvalue())
        self.assertTrue(result['CPU_dry_only'])
        self.assertEqual(result['resource_request']['physical_gpu_indices'], [5])
        self.assertEqual(result['optimizer_steps'], 0)
        self.assertIs(parent.build.__globals__['probe'], worker)
        self.assertIs(worker.run_component.__globals__['mapped_dense'], worker.mapped_dense)
        self.assertEqual(parent.controls.load(parent.CONFIG)['command'][-3], str(Path(worker.__file__).resolve()))
        self.assertFalse(torch.cuda.is_initialized())

    def test_final_parent_exact_review_kind_and_original_resource_math(self):
        self.assertIn('actual_MLP_dense_cache_BCB_v3_independent_source_review', parent.review_gate.__code__.co_consts)
        config = parent.controls.load(parent.CONFIG)
        self.assertEqual(config['component_contract'], worker.CONTRACT)
        self.assertEqual(config['resource_request']['cpu_threads'], 2)
        self.assertEqual(config['resource_request']['host_ram_peak_gib_estimate'] + config['resource_request']['host_ram_reserve_gib'], 8)
        self.assertEqual(config['resource_request']['per_gpu_peak_vram_gib_estimate'], 4)
        self.assertIs(worker.execution_gate.__globals__['preflight'], worker.preflight)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
