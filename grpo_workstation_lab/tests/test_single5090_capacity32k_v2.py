"""Namespace/current-boot successor checks; no actual model or CUDA execution."""
import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import single5090_capacity32k_parent_v2 as parent
import single5090_capacity_numeric_v1 as original
import torch


class CurrentCapacityChecks(unittest.TestCase):
    def setUp(self):
        self.model_spec = {'path': str(parent.CURRENT_MODEL_RECEIPT), 'sha256': parent.sha(parent.CURRENT_MODEL_RECEIPT)}
        parent.configure_namespace('SINGLE5090CAPACITYCPU1', 8057, 1, self.model_spec)

    def tearDown(self):
        self.assertFalse(parent.OUT.exists()); self.assertFalse(parent.TMP.exists())
        self.assertFalse(torch.cuda.is_initialized())

    def test_three_fresh_UUID_namespaces_keep_original_numeric_settings_and_64GiB_bounds(self):
        seen = set()
        for gpu in (0, 1, 5):
            parent.configure_namespace('SINGLE5090CAPACITYCPU' + str(gpu), 8057 + gpu, gpu, self.model_spec)
            manifest = parent.build(); args = manifest['actor_argv']; req = manifest['resource_request']
            expected = parent._sealed_capacity.actor_argv()
            expected[expected.index('--port') + 1] = str(8057 + gpu)
            self.assertEqual(args, expected)
            self.assertEqual(req['physical_gpu_indices'], [gpu])
            self.assertEqual(req['gpu_uuids'], [parent.load(LAB / 'inventory/hardware.json')['gpus'][gpu]['uuid']])
            self.assertEqual((req['host_ram_peak_gib_estimate'], req['cpu_threads'], req['timeout_seconds'],
                req['docker_slots'], req['per_gpu_reserve_gib']), (64, 8, 900, 0, 2))
            self.assertEqual(manifest['current_checkpoint_full_hash_and_identity'], self.model_spec)
            self.assertEqual(manifest['kernel_boot_id'], Path('/proc/sys/kernel/random/boot_id').read_text().strip())
            self.assertEqual(parent.numeric.OUT, parent.OUT); self.assertEqual(parent.numeric.GPU, gpu)
            self.assertFalse(manifest['policy_density_qualified']); self.assertFalse(manifest['optimizer_admission'])
            self.assertTrue(all(parent.sha(parent.ROOT / name) == digest for name, digest in manifest['source_sha256'].items()))
            seen.add(parent.TMP)
        self.assertEqual(len(seen), 3)
        for ident, port, gpu in (('SINGLE5090CAPACITY../x', 8057, 1), ('other', 8057, 1),
            ('SINGLE5090CAPACITYCPU1', 80, 1), ('SINGLE5090CAPACITYCPU1', 8057, 6),
            ('SINGLE5090CAPACITYCPU1', 8057, True)):
            with self.assertRaises(AssertionError): parent.configure_namespace(ident, port, gpu, self.model_spec)

    def test_current_boot_receipt3_gate_requires_explicit_hash_path_and_current_file_identity(self):
        self.assertEqual(parent.model_identity()['boot_id'], Path('/proc/sys/kernel/random/boot_id').read_text().strip())
        bad = {'path': self.model_spec['path'], 'sha256': '0' * 64}
        parent.configure_namespace('SINGLE5090CAPACITYCPU1', 8057, 1, bad)
        with self.assertRaisesRegex(ValueError, 'Pinned input changed'): parent.build()
        old = {'path': str(parent.previous.MODEL_RECEIPT), 'sha256': parent.sha(parent.previous.MODEL_RECEIPT)}
        with self.assertRaises(AssertionError): parent.configure_namespace('SINGLE5090CAPACITYCPU1', 8057, 1, old)
        parent.configure_namespace('SINGLE5090CAPACITYCPU1', 8057, 1, self.model_spec)
        with patch.object(parent.proof, 'checkpoint_gate', side_effect=ValueError('actual stat or boot differs')):
            with self.assertRaisesRegex(ValueError, 'stat or boot'): parent.build()

    def test_request_response_reserve_arithmetic_and_original_error_wrappers_are_unchanged(self):
        self.assertEqual(parent.numeric.request_body(), original.request_body())
        for name in ('request_body', 'verify_response', 'peak_free_bound', 'patch_runner'):
            old, now = getattr(original, name).__code__, getattr(parent.numeric, name).__code__
            self.assertEqual(now.co_code, old.co_code); self.assertEqual(now.co_consts, old.co_consts)
        self.assertEqual(len(parent.numeric.request_body()['prompt']), 32760)
        self.assertEqual(parent.numeric.request_body()['max_tokens'], 8)
        self.assertEqual(parent.numeric.peak_free_bound(5 * 2**30, 20 * 2**30, 24 * 2**30), 2**30)
        self.assertEqual(parent.numeric._edits, {'artifact': 1, 'unit': 1, 'observed_gpu': 1, 'startup_gpu': 1})

    def test_memory_observer_records_each_selected_GPU_and_preserves_two_GiB_failure(self):
        cuda = {'synchronize': lambda: None, 'current_device': lambda: 0, 'device_count': lambda: 1,
            'mem_get_info': lambda device: (4 * 2**30, 32 * 2**30),
            'memory_allocated': lambda device: 20 * 2**30, 'memory_reserved': lambda device: 21 * 2**30,
            'max_memory_allocated': lambda device: 20 * 2**30, 'max_memory_reserved': lambda device: 22 * 2**30,
            'get_device_properties': lambda device: object()}
        with tempfile.TemporaryDirectory(dir=LAB / 'experiments', prefix='CPU-CAPACITY-NUMERIC-') as directory:
            for gpu in (0, 1, 5):
                parent.numeric.configure_namespace('SINGLE5090CAPACITYCPU' + str(gpu), gpu)
                with patch.object(parent.numeric, 'OUT', Path(directory)), patch.object(parent.numeric, '_sequence', 0), \
                    patch.multiple(torch.cuda, **cuda), patch.dict(os.environ, {'INVOCATION_ID': 'CPU-not-actual-GPU'}):
                    parent.numeric.record(object(), 'execute_model')
                path = Path(directory) / f'numeric-memory-{os.getpid()}.jsonl'
                row = json.loads(path.read_text().splitlines()[-1])
                self.assertEqual(row['physical_gpu_index'], gpu); self.assertEqual(row['visible_cuda_device'], 0)
                self.assertEqual(row['conservative_free_at_peak_reserved_bytes'], 3 * 2**30)
                self.assertFalse(row['policy_density_qualified'])
            with patch.object(parent.numeric, 'OUT', Path(directory)), patch.object(parent.numeric, '_sequence', 0), \
                patch.multiple(torch.cuda, **cuda), patch.object(torch.cuda, 'mem_get_info', return_value=(2 * 2**30, 32 * 2**30)), \
                patch.dict(os.environ, {'INVOCATION_ID': 'CPU-not-actual-GPU'}):
                with self.assertRaisesRegex(ValueError, 'failed2GiB reserve'): parent.numeric.record(object(), 'execute_model')

    def test_worker_rebuilt_controls_and_private_paths_refuse_before_side_effects(self):
        manifest = parent.build()
        with tempfile.TemporaryDirectory(dir=LAB / 'experiments', prefix='CPU-CAPACITY-WORKER-') as directory:
            packet = Path(directory) / 'CPU_packet.json'; packet.write_text(json.dumps({'CPU_checks_passed': 6, 'CUDA_initialized': False}))
            manifest['source_sha256'][str(packet.relative_to(parent.ROOT))] = parent.sha(packet)
            manifest['actor_argv'][manifest['actor_argv'].index('--max-model-len') + 1] = '65536'
            original_load = parent.load
            def load(path): return manifest if path == parent.OUT / 'manifest.json' else original_load(path)
            with patch.object(parent, 'PACKET', packet), patch.object(parent, 'load', side_effect=load), \
                patch.object(parent, '_numeric_worker') as worker:
                with self.assertRaises(AssertionError): parent.worker(parent.OUT / 'manifest.json')
                worker.assert_not_called()
            with patch.object(parent, 'load', side_effect=load), patch.object(parent, '_numeric_request') as request:
                with self.assertRaises(AssertionError): parent.capacity_request()
                request.assert_not_called()
            with patch.dict(os.environ, {}, clear=True):
                runpy.run_path(str(parent.SITE / 'sitecustomize.py'))

    def test_clean_environment_and_default_or_missing_proof_cli_perform_no_actions(self):
        parent.configure_namespace('SINGLE5090CAPACITYCPU5', 8062, 5, self.model_spec)
        with patch.dict(os.environ, {'VLLM_PP_LAYER_PARTITION': '20,20,20', 'GRPO_LAB_CAPTURE_DIR': '/wrong',
            'OPENAI_API_KEY': 'CPU-fixture', 'CUDA_VISIBLE_DEVICES': '6'}):
            env = parent.environment(parent.OUT / 'cache')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '5'); self.assertEqual(env['VLLM_USE_V2_MODEL_RUNNER'], '1')
        self.assertNotIn('VLLM_PP_LAYER_PARTITION', env); self.assertNotIn('GRPO_LAB_CAPTURE_DIR', env)
        self.assertNotIn('OPENAI_API_KEY', env)
        self.assertEqual(env['GRPO_SINGLE5090_CAPACITY_MANIFEST'], str(parent.OUT / 'manifest.json'))
        self.assertEqual(env['TMPDIR'], str(parent.TMP))
        with patch.object(parent.parent, 'launch') as launch, patch.object(sys, 'argv', ['parent']), \
            contextlib.redirect_stdout(io.StringIO()) as output:
            parent.main()
        self.assertEqual(json.loads(output.getvalue())['status'], 'CPU_source_only_current_boot_receipt3_and_namespace_required')
        launch.assert_not_called()
        with patch.object(parent.parent, 'launch') as launch, patch.object(sys, 'argv',
            ['parent', '--id', 'SINGLE5090CAPACITYCPU1', '--port', '8057', '--gpu', '1', '--execute']):
            with self.assertRaises(AssertionError): parent.main()
            launch.assert_not_called()


if __name__ == '__main__': unittest.main()
