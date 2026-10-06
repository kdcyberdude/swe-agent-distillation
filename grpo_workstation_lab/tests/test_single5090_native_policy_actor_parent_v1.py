"""CPU checks for PP1 namespaces, actual proof boundaries and immutable exports."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters'), str(LAB / 'tests')]
import single5090_native_policy_actor_parent_v1 as actor
import single5090_capacity32k_parent_v1 as numeric
import test_resume_head_updated_acting_actor_parent_v1 as export_fixture


class PP1ParentChecks(unittest.TestCase):
    def setUp(self):
        actor.configure_namespace('RESUMHEADPP1CPU1', 8055, 1)
        self.temp = tempfile.TemporaryDirectory(dir=LAB / 'experiments', prefix='CPU-PP1-PARENT-')
        self.directory = Path(self.temp.name)
        self.owner = {'unit': numeric.UNIT, 'main_pid': 12345, 'main_start_ticks': 54321,
            'invocation_id': 'a' * 32, 'control_group': '/CPU-fixture-not-runtime'}
        with patch.object(numeric.previous, 'model_identity'):
            self.manifest = numeric.build()
        self.write('manifest.json', self.manifest)
        self.write('parent_owned_v1.json', self.owner)
        self.capacity = {'CPU_fixture_not_actual_GPU': True, 'status': 'actual_single5090_numeric32768_capacity_pass',
            'input_tokens': 32760, 'output_tokens': 8, 'combined_tokens': 32768,
            'min_peak_free_bound_bytes': 3 * 2**30, 'policy_density_qualified': False, 'optimizer_admission': False,
            'manifest_sha256': actor.sha(self.directory / 'manifest.json'), 'actor_owner': self.owner,
            'resident': {'text_start_layer': 0, 'text_end_layer': 60, 'layer_count': 60,
                'physical_gpu_index': 1, 'visible_cuda_device': 0, 'invocation_id': 'a' * 32, 'time_ns': time.time_ns()}}
        self.capacity_spec = self.write('capacity_result.json', self.capacity)
        self.model_spec = {'path': str(actor.ordinary.MODEL_RECEIPT), 'sha256': actor.sha(actor.ordinary.MODEL_RECEIPT)}

    def tearDown(self):
        self.temp.cleanup()
        self.assertFalse(actor.OUT.exists()); self.assertFalse(actor.TMP.exists())

    def write(self, name, row):
        path = self.directory / name
        path.write_text(json.dumps(row))
        return {'path': str(path), 'sha256': actor.sha(path)}

    def build(self, **kwargs):
        # This isolated fixture cannot satisfy the current-boot full model hash.
        # The production gate is unchanged and separately asserted below.
        with patch.object(actor.proof, 'checkpoint_gate') as checkpoint:
            manifest = actor.build(actor.policy_config(), self.capacity_spec, self.model_spec, **kwargs)
            checkpoint.assert_called_once_with(self.model_spec)
        return manifest

    def test_namespaces_allow_only_safe_ids_ports_and_selected5090s(self):
        seen = set()
        for gpu in (0, 1, 5):
            actor.configure_namespace('RESUMHEADPP1CPU' + str(gpu), 8055 + gpu, gpu)
            seen.add(actor.TMP)
            self.assertEqual(actor.UNIT, 'grpo-lab-' + actor.IDENT.lower() + '.service')
            self.assertEqual(actor.OUT, LAB / 'experiments' / actor.IDENT)
            self.assertTrue(str(actor.TMP).startswith('/tmp/rshpp1-'))
        self.assertEqual(len(seen), 3)
        for ident, port, gpu in (('RESUMHEADPP1../escape', 8055, 1), ('other', 8055, 1),
            ('RESUMHEADPP1CPU1', True, 1), ('RESUMHEADPP1CPU1', 80, 1),
            ('RESUMHEADPP1CPU1', 8055, 2), ('RESUMHEADPP1CPU1', 8055, True)):
            with self.assertRaises(AssertionError): actor.configure_namespace(ident, port, gpu)

    def test_base_build_has_exact_geometry_numeric_controls_and_no_qualification(self):
        manifest = self.build(); args = manifest['actor_argv']; req = manifest['resource_request']
        expected = {'--pipeline-parallel-size': '1', '--tensor-parallel-size': '1', '--max-model-len': '32768',
            '--max-num-seqs': '1', '--max-num-batched-tokens': '1024', '--kv-cache-memory-bytes': '4831838208',
            '--block-size': '16', '--max-lora-rank': '32', '--lora-dtype': 'bfloat16', '--logprobs-mode': 'raw_logprobs',
            '--port': '8055', '--tool-call-parser': 'gemma4', '--reasoning-parser': 'gemma4'}
        for name, value in expected.items(): self.assertEqual(args[args.index(name) + 1], value)
        for flag in ('--no-async-scheduling', '--enable-lora', '--enable-prefix-caching', '--enable-auto-tool-choice'):
            self.assertIn(flag, args)
        self.assertNotIn('--lora-modules', args); self.assertNotIn('--cpu-offload-gb', args)
        self.assertEqual(json.loads(args[args.index('--compilation-config') + 1]),
            {'inductor_compile_config': {'emulate_precision_casts': True}})
        self.assertEqual((req['physical_gpu_indices'], req['host_ram_peak_gib_estimate'], req['cpu_threads'],
            req['timeout_seconds'], req['docker_slots'], req['per_gpu_reserve_gib']), ([1], 64, 8, 12000, 0, 2))
        self.assertEqual((manifest['schema_version'], manifest['native_policy_geometry']), (2, actor.geometry.GEOMETRY))
        self.assertFalse(manifest['strict_native_density_qualified']); self.assertFalse(manifest['optimizer_admission'])
        self.assertFalse(manifest['actual_GPU_resume_verified_by_this_CPU_parent'])
        self.assertTrue(all(actor.sha(actor.ROOT / name) == digest for name, digest in manifest['source_sha256'].items()))
        command = actor.parent.lease.systemd_command(manifest)
        self.assertIn('--property=MemoryMax=' + str(64 * 2**30), command)
        self.assertIn('--property=MemorySwapMax=0', command)
        self.assertIn('--property=KillMode=control-group', command)

    def test_capacity_proof_must_match_selected_GPU_this_boot_and_frozen_controls(self):
        self.assertEqual(actor.capacity_prerequisite(self.capacity_spec)['combined_tokens'], 32768)
        actor.configure_namespace('RESUMHEADPP1CPU0', 8055, 0)
        with self.assertRaises(AssertionError): actor.capacity_prerequisite(self.capacity_spec)
        actor.configure_namespace('RESUMHEADPP1CPU1', 8055, 1)
        for key, value in (('time_ns', 1), ('invocation_id', 'b' * 32), ('physical_gpu_index', 5)):
            changed = copy.deepcopy(self.capacity); changed['resident'][key] = value
            with self.assertRaises(AssertionError): actor.capacity_prerequisite(self.write('changed.json', changed))
        bad = copy.deepcopy(self.manifest); bad['actor_argv'][bad['actor_argv'].index('--max-model-len') + 1] = '65536'
        self.write('manifest.json', bad)
        changed = copy.deepcopy(self.capacity); changed['manifest_sha256'] = actor.sha(self.directory / 'manifest.json')
        with self.assertRaises(AssertionError): actor.capacity_prerequisite(self.write('changed.json', changed))
        self.write('manifest.json', self.manifest)
        bad = copy.deepcopy(self.manifest); bad['source_sha256'][str(Path(numeric.__file__).relative_to(actor.ROOT))] = '0' * 64
        self.write('manifest.json', bad)
        changed['manifest_sha256'] = actor.sha(self.directory / 'manifest.json')
        with self.assertRaises(AssertionError): actor.capacity_prerequisite(self.write('changed.json', changed))

    def test_host48_needs_actual_pinned_cgroup_peak_and_eight_GiB_margin(self):
        with self.assertRaisesRegex(AssertionError, 'actual pinned host highwater'): self.build(ram=48)
        row = {'CPU_fixture_not_actual_measurement': True, 'kind': 'single5090_capacity_actual_host_highwater_v1',
            'root_authorized_once': True, 'actual_capacity': self.capacity_spec, 'original_owner': self.owner,
            'kernel_boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'actual_properties': {'MemoryPeak': 40 * 2**30, 'MemoryMax': 64 * 2**30, 'MemorySwapMax': 0},
            'full32768_capacity_request_complete': True, 'scope': 'actual_capacity_owner_cgroup_MemoryPeak'}
        spec = self.write('host_peak.json', row)
        self.assertEqual(self.build(ram=48, host_spec=spec)['resource_request']['host_ram_peak_gib_estimate'], 48)
        for field in ('peak', 'capacity', 'boot'):
            bad = copy.deepcopy(row)
            if field == 'peak': bad['actual_properties']['MemoryPeak'] += 1
            if field == 'capacity': bad['actual_capacity']['sha256'] = '0' * 64
            if field == 'boot': bad['kernel_boot_id'] = 'older-boot'
            with self.assertRaises(AssertionError): self.build(ram=48, host_spec=self.write('host_peak.json', bad))
        with self.assertRaises(AssertionError): self.build(ram=64, host_spec=spec)

    def test_environment_removes_inherited_geometry_secrets_and_binds_private_paths(self):
        manifest = self.build()
        with patch.dict(os.environ, {'GRPO_LAB_CAPTURE_DIR': '/wrong', 'VLLM_PP_LAYER_PARTITION': '20,20,20',
            'VLLM_CPU_OFFLOAD_GB': '8', 'OPENAI_API_KEY': 'CPU-fixture', 'CUDA_VISIBLE_DEVICES': '6'}):
            env = actor.environment(manifest, actor.OUT / 'cache')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '1'); self.assertEqual(env['VLLM_USE_V2_MODEL_RUNNER'], '1')
        self.assertNotIn('VLLM_PP_LAYER_PARTITION', env); self.assertNotIn('VLLM_CPU_OFFLOAD_GB', env)
        self.assertNotIn('OPENAI_API_KEY', env)
        for suffix, key in (('capture', 'GRPO_LAB_CAPTURE_DIR'), ('imports', 'GRPO_LAB_V2_IMPORT_DIR'),
            ('resident', 'GRPO_LAB_V2_RESIDENT_DIR')):
            self.assertEqual(env[key], str(actor.OUT / suffix))
        self.assertEqual(env['GRPO_LAB_CURRENT_HEAD_MANIFEST'], str(actor.OUT / 'manifest.json'))
        self.assertEqual(env['TMPDIR'], str(actor.TMP)); self.assertEqual(env['VLLM_RPC_BASE_PATH'], str(actor.TMP))
        self.assertEqual(env['PYTHONPATH'].split(':')[0], str(actor.SITE))

    def test_real_tiny_CPU_export_is_byte_checked_and_all_six_rank_states_are_required(self):
        fixture = export_fixture.UpdatedActorParentChecks()
        fixture.setUp()
        try:
            config = actor.policy_config(fixture.directory, 'CPU-iteration-1', 'CPU-updated-alias', fixture.checkpoint)
            with patch.object(actor.proof, 'checkpoint_gate'):
                manifest = actor.build(config, self.capacity_spec, self.model_spec)
            self.assertEqual(manifest['actor_argv'][-2:], ['--lora-modules', 'CPU-updated-alias=' + str(fixture.directory)])
            self.assertEqual(manifest['actual_export_identity']['adapter_tensor_sha256'], fixture.checkpoint)
            self.assertEqual(manifest['actual_export_identity']['updates_completed'], 1)
            self.assertEqual(manifest['native_policy_geometry'], actor.geometry.GEOMETRY)
            for name in actor.updated.adapter.FILES:
                relative = str((fixture.directory / name).relative_to(actor.ROOT))
                self.assertEqual(manifest['source_sha256'][relative], actor.sha(fixture.directory / name))
            (fixture.directory / 'rng-rank5.pt').write_bytes(b'changed CPU fixture')
            with self.assertRaises(AssertionError): actor.updated.verify_actual_export(config)
            with self.assertRaises(AssertionError): actor.policy_config(None, 'CPU-iteration-1', 'alias', fixture.checkpoint)
        finally:
            fixture.tearDown()

    def test_worker_refuses_nonroot_path_and_altered_controls_before_side_effects(self):
        manifest = self.build()
        packet_spec = self.write('CPU_packet.json', {'CPU_checks_passed': 8, 'CUDA_initialized': False})
        manifest['source_sha256'][str(Path(packet_spec['path']).relative_to(actor.ROOT))] = packet_spec['sha256']
        manifest['actor_argv'][manifest['actor_argv'].index('--max-model-len') + 1] = '65536'
        original_load = actor.load
        def load(target): return manifest if target == actor.OUT / 'manifest.json' else original_load(target)
        read_text = Path.read_text
        def read(target, *args, **kwargs):
            return '0::/' + actor.UNIT if target == Path('/proc/self/cgroup') else read_text(target, *args, **kwargs)
        with patch.object(actor, 'PACKET', Path(packet_spec['path'])), patch.object(actor, 'load', side_effect=load), \
            patch.object(actor.proof, 'checkpoint_gate'), patch.object(Path, 'read_text', read), \
            patch.dict(os.environ, {'INVOCATION_ID': 'CPU-not-actual-owner'}), patch.object(os, 'execvpe') as execute, \
            patch.object(actor.ownership, 'create') as create:
            with self.assertRaises(AssertionError): actor.worker(actor.OUT / 'manifest.json')
            execute.assert_not_called(); create.assert_not_called()
        # Current-boot model gate errors must also propagate before any launch.
        with patch.object(actor.proof, 'checkpoint_gate', side_effect=ValueError('wrong boot')):
            with self.assertRaisesRegex(ValueError, 'wrong boot'):
                actor.build(actor.policy_config(), self.capacity_spec, self.model_spec)

    def test_default_and_missing_actual_inputs_never_launch_or_create_resources(self):
        with patch.object(actor.parent, 'launch') as launch, patch.object(actor.parent, 'resource_preflight') as preflight, \
            patch.object(sys, 'argv', ['parent']), contextlib.redirect_stdout(io.StringIO()) as output:
            actor.main()
        self.assertEqual(json.loads(output.getvalue())['status'], 'CPU_source_only_actual_capacity_required')
        launch.assert_not_called(); preflight.assert_not_called()
        for args in (['--id', 'RESUMHEADPP1CPU1', '--port', '8055', '--gpu', '1', '--execute'],
            ['--id', 'RESUMHEADPP1CPU1', '--port', '8055', '--gpu', '1', '--adapter', str(self.directory)]):
            with patch.object(actor.parent, 'launch') as launch, patch.object(sys, 'argv', ['parent', *args]):
                with self.assertRaises(AssertionError): actor.main()
                launch.assert_not_called()


if __name__ == '__main__': unittest.main()
