"""CPU-only two-arm metadata/default/qualification boundary fixtures."""
import contextlib
import copy
import importlib.util
import io
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / 'orchestration/root_qualify_actual_final_paired_PP1_v1.py'
spec = importlib.util.spec_from_file_location('final_pair_warm', PATH)
c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)


def normalized(argv):
    result, index = [], 0
    while index < len(argv):
        if argv[index] in ('--host', '--port', '--served-model-name', '--lora-modules'):
            index += 2
        else:
            result.append(argv[index]); index += 1
    return result


def fixture():
    base = {'enabled': True, 'density_basis': 'shared_native_backbone_independent_current_head',
        'policy_version': 'base', 'policy_alias': 'model', 'policy_checkpoint': 'kaggle:base/2',
        'base_checkpoint_sha256': 'b' * 64, 'single_update_only': True, 'combined_token_ceiling': 32768}
    final = {**base, 'policy_version': 'native-p4', 'policy_alias': 'updated', 'policy_checkpoint': 'a' * 64,
        'adapter_directory': '/saved/updated', 'adapter_lora_id': 1,
        'adapter_files_sha256': {name: 'c' * 64 for name in (
            'adapter_config.json', 'adapter_manifest.json', 'adapter_model.safetensors', 'training_state.json')}}
    manifests, servers = [], []
    for index, config in enumerate((base, final)):
        identity, port, gpu = c.ACTORS[index], c.PORTS[index], c.GPUS[index]
        argv = ['vllm', 'serve', 'model', '--host', '127.0.0.1', '--port', str(port),
            '--served-model-name', 'model', '--pipeline-parallel-size', '1', '--max-model-len', '32768', '--enable-lora']
        if index: argv += ['--lora-modules', 'updated=/saved/updated']
        manifests.append({'id': identity, 'unit': 'grpo-lab-' + identity.lower() + '.service',
            'actor_manifest_kind': 'single5090_native_current_head_actor_v1', 'current_head_capture': config,
            'resource_request': {'ports': [port], 'physical_gpu_indices': [gpu],
                'host_ram_peak_gib_estimate': 48, 'cpu_threads': 8, 'timeout_seconds': 12000, 'per_gpu_reserve_gib': 2},
            'actor_argv': argv, 'actual_export_identity': None if not index else {
                'path': '/saved/updated', 'policy_version': 'native-p4', 'alias': 'updated', 'adapter_tensor_sha256': 'a' * 64}})
        servers.append({'argv': argv, 'physical_gpu_indices': [gpu], 'max_model_len': 32768,
            'adapter_state': 'none_loaded' if not index else 'configured_id1_actual_selection_pending'})
    argv = ['vllm', 'serve', 'model', '--port', '8040', '--pipeline-parallel-size', '3', '--max-model-len', '32768']
    manifests.append({'id': c.FROZEN, 'unit': 'grpo-lab-' + c.FROZEN.lower() + '.service',
        'actor_manifest_kind': 'resum_frozen_compactor_actor_v1', 'frozen_policy': True,
        'current_head_capture_enabled': False, 'actor_argv': argv,
        'resource_request': {'ports': [8040], 'physical_gpu_indices': [2, 3, 4],
            'host_ram_peak_gib_estimate': 48, 'cpu_threads': 8, 'timeout_seconds': 12000, 'per_gpu_reserve_gib': 1}})
    servers.append({'argv': argv, 'physical_gpu_indices': [2, 3, 4], 'max_model_len': 32768})
    return (base, final), manifests, servers


class CPU(unittest.TestCase):
    def test_default_never_reads_files_or_calls_execute(self):
        with patch.object(Path, 'read_bytes', side_effect=AssertionError('no file reads')), \
                patch.object(Path, 'read_text', side_effect=AssertionError('no file reads')), \
                patch.object(c, 'execute', side_effect=AssertionError('no runtime')), \
                contextlib.redirect_stdout(io.StringIO()):
            result = c.main([])
        self.assertEqual(result['HTTP_requests'], 0)
        self.assertEqual(result['runtime_actions'], 0)
        self.assertFalse(result['six_iteration_completion_or_native_qualification_claimed'])

    def test_exact_metadata_and_wrong_arm_geometry_refusal(self):
        configs, manifests, servers = fixture()
        c.metadata_guard(configs, manifests, servers, normalized)
        mutations = (
            lambda m, s: m[0]['resource_request'].update(physical_gpu_indices=[0]),
            lambda m, s: s[0].update(adapter_state='configured_id1_actual_selection_pending'),
            lambda m, s: m[1]['actual_export_identity'].update(adapter_tensor_sha256='d' * 64),
            lambda m, s: m[2].update(current_head_capture={}),
            lambda m, s: m[2]['resource_request'].update(timeout_seconds=13000),
        )
        for mutation in mutations:
            m, s = copy.deepcopy((manifests, servers)); mutation(m, s)
            with self.assertRaises(AssertionError): c.metadata_guard(configs, m, s, normalized)

    def test_parallel_exact_two_arm_policy_replacement_and_original_pop(self):
        configs, _, _ = fixture()
        skeleton = {'policy': {'version': 'old'}, 'updated_policy_current_head_qualification': {'old': True},
            'current_checkpoint_full_hash_and_identity': {'saved': True}, 'untouched': ['original']}
        before = copy.deepcopy(skeleton); barrier = threading.Barrier(2)
        calls = []
        def original(identity, port, seed, binding, frozen, frozen_port):
            self.assertEqual(binding.pop('updated_policy_current_head_qualification'), {'old': True})
            self.assertEqual(binding['untouched'], ['original']); barrier.wait(timeout=3)
            calls.append((identity, port, seed, frozen, frozen_port, copy.deepcopy(binding['policy'])))
            binding['updated_policy_current_head_qualification'] = {'case': {'path': identity + '/case', 'sha256': 'a' * 64},
                'http': {'path': identity + '/http', 'sha256': 'b' * 64}}
            return binding
        bundle = c.qualify_two(configs, skeleton, original)
        self.assertEqual(skeleton, before)
        self.assertEqual(set(bundle), {'policy_bindings', 'native_qualifications'})
        self.assertEqual(set(bundle['policy_bindings']), set(c.ARMS))
        self.assertEqual(set(bundle['native_qualifications']), set(c.ARMS))
        self.assertEqual(sorted(call[:5] for call in calls), sorted(zip(c.ACTORS, c.PORTS, c.SEEDS,
            (c.FROZEN,) * 2, (c.FROZEN_PORT,) * 2)))
        for arm, config in zip(c.ARMS, configs):
            binding = bundle['policy_bindings'][arm]
            self.assertEqual(binding['policy'], {name: config['policy_' + name] for name in ('version', 'alias', 'checkpoint')})
            self.assertEqual(bundle['native_qualifications'][arm], binding['updated_policy_current_head_qualification'])

    def test_execute_rejects_pending_export_before_import_or_IO(self):
        with patch.object(Path, 'read_bytes', side_effect=AssertionError('no file reads')):
            with self.assertRaisesRegex(AssertionError, 'Exact actual final config'): c.execute(None, None)


if __name__ == '__main__': unittest.main()
