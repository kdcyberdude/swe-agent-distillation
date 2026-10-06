"""CPU-only geometry, workload, resource and strict metric checks."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import local_head8_attention_component_v1 as probe
import launch_local_head8_attention_component_parent_v1 as parent


class Component(unittest.TestCase):
    def test_exact_lengths_geometry_loop_calls_and_unchanged_byte_traffic(self):
        config = parent.controls.load(LAB.parent / 'models/gemma-4-31b-it-qat-w4a16-ct/config.json')['text_config']
        self.assertEqual([case['length'] for case in probe.CONTRACT['cases']], [2053, 32768])
        for case in probe.CONTRACT['cases']:
            self.assertEqual((case['query_heads'], case['kv_heads'], case['dimension'], case['window']),
                             (config['num_attention_heads'], config['num_key_value_heads'], config['head_dim'], config['sliding_window']))
            old, new = probe.loop_model(case, 4), probe.loop_model(case, 8)
            self.assertEqual(old['autograd_calls'], 2 * new['autograd_calls'])
            self.assertEqual(old['KV_D2H_calls'], 2 * new['KV_D2H_calls'])
            self.assertEqual(old['KV_D2H_bytes'], new['KV_D2H_bytes'])
        self.assertEqual(probe.loop_model(probe.CONTRACT['cases'][1], 8)['autograd_calls'], 128)
        self.assertEqual(probe.screen.GATE['output_mean_abs_max'], .01)
        self.assertEqual(probe.screen.GATE['gradient_mean_abs_max'], .05)
        self.assertFalse(torch.cuda.is_initialized())

    def test_fresh_single_gpu_parent_is_bounded_and_no_runtime_called(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / 'missing_manifest.json')
            process = subprocess.run([sys.executable, str(Path(probe.__file__).resolve()), '--manifest', missing],
                env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
                     'PYTHONDONTWRITEBYTECODE': '1'}, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn('FileNotFoundError', process.stderr)
            self.assertIn(missing, process.stderr)
            self.assertNotIn('ModuleNotFoundError', process.stderr)
        for gpu in (0, 1, 5):
            manifest = parent.build('LOCALHEAD8ATTENTIONCPU' + str(gpu), gpu, 29821 + gpu)
            request = manifest['resource_request']
            self.assertEqual(request['physical_gpu_indices'], [gpu])
            self.assertEqual(request['cpu_threads'], 2)
            self.assertEqual(request['host_ram_peak_gib_estimate'] + request['host_ram_reserve_gib'], 8)
            self.assertEqual(request['per_gpu_peak_vram_gib_estimate'], 4)
            self.assertEqual(request['docker_slots'], 0)
            self.assertIn('--nproc-per-node=1', manifest['command'])
            self.assertFalse(manifest['full_model_loaded'])
            self.assertEqual(manifest['optimizer_steps'], 0)
        for args in (('BADID', 0, 29821), ('LOCALHEAD8ATTENTIONCPU', 6, 29821),
                     ('LOCALHEAD8ATTENTIONCPU', True, 29821), ('LOCALHEAD8ATTENTIONCPU', 0, 80)):
            with self.assertRaises(RuntimeError): parent.build(*args)
        self.assertFalse(torch.cuda.is_initialized())

    def test_strict_metrics_finite_and_same_asymmetric_input_cotangent(self):
        case = {**probe.CONTRACT['cases'][0], 'length': 5, 'dimension': 8}
        values, dy = probe.reused.inputs(case, 123)
        repeated, repeated_dy = probe.reused.inputs(case, 123)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(values, repeated)))
        self.assertTrue(torch.equal(dy, repeated_dy))
        self.assertFalse(torch.equal(values[1], values[2]))
        self.assertTrue(probe.strict_compare(dy, repeated_dy)['exact_equal'])
        repeated_dy[0, 0, 0, 0] += 1
        self.assertFalse(probe.strict_compare(dy, repeated_dy)['exact_equal'])
        bad = dy.clone(); bad[0, 0, 0, 0] = float('nan')
        with self.assertRaises(RuntimeError): probe.strict_compare(dy, bad)
        positive_zero = torch.tensor([0.], dtype=torch.bfloat16)
        negative_zero = torch.tensor([-0.], dtype=torch.bfloat16)
        comparison = probe.strict_compare(positive_zero, negative_zero)
        self.assertTrue(comparison['numeric_exact_equal'])
        self.assertFalse(comparison['exact_equal'])
        differences = {'output': {'mean_abs': .010001, 'max_abs': .02},
                       **{key: {'mean_abs': 0., 'max_abs': 0.} for key in ('q', 'k', 'v')}}
        self.assertFalse(probe.screen.passes_gate(differences))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
