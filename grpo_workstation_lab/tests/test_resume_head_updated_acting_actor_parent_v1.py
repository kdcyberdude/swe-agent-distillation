"""Source-only readiness and real tiny CPU export identity; no actor launch."""
import copy
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters'), str(LAB / 'tests')]
import torch
from safetensors.torch import save_file
import resume_head_updated_acting_actor_parent_v1 as actor
import resum_grpo_training_native_value_v4 as learner
import check_nonzero_lora
import native_current_head_adapter_resident_v1 as resident
import native_current_head_scheduler_finish_v1 as finish
from types import SimpleNamespace as NS


class UpdatedActorParentChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=LAB / 'experiments', prefix='CPU-UPDATED-ACTOR-PARENT-')
        self.directory = Path(self.temp.name)
        self.names = {f'base_model.model.model.language_model.layers.0.self_attn.{target}.lora_{letter}.weight': (2, 2)
            for target in ('q_proj', 'v_proj') for letter in ('A', 'B')}
        values = {name: torch.ones(shape, dtype=torch.bfloat16) for name, shape in self.names.items()}
        save_file(values, self.directory / 'adapter_model.safetensors')
        digest = hashlib.sha256()
        for name in sorted(values):
            digest.update(name.encode()); digest.update(values[name].view(torch.uint8).numpy().tobytes())
        self.checkpoint = digest.hexdigest()
        learner.configure_policy_factory(learner.POLICY_FACTORIES[0])
        source = actor.load(actor.LEARNER_PACKET)['source_sha256']
        config = {'r': 32, 'lora_alpha': 64, 'target_modules': ['q_proj', 'v_proj'], 'bias': 'none',
            'lora_dropout': 0, 'peft_type': 'LORA', 'base_model_name_or_path': str(actor.MODEL)}
        adapter = {'adapter_dtype': 'bfloat16', 'tensor_sha256': self.checkpoint,
            'safetensors_file_sha256': actor.sha(self.directory / 'adapter_model.safetensors')}
        rank_states = {}
        for rank in range(6):
            torch.save({'state': {}, 'param_groups': []}, self.directory / f'optimizer-rank{rank}.pt')
            torch.save({'cpu': torch.get_rng_state(), 'cuda': None}, self.directory / f'rng-rank{rank}.pt')
            rank_states[str(rank)] = {name: actor.sha(self.directory / f'{name}-rank{rank}.pt') for name in ('optimizer', 'rng')}
        state = {'CPU_fixture_not_actual_training': True, 'contract': learner.CONTRACT, 'source_sha256': source,
            'base_sha256': actor.adapter.BASE_SHA, 'policy_version': 'CPU-iteration-1', 'adapter_sha256': self.checkpoint,
            'updates_completed': 1, 'applied_prepared_sha256': ['a' * 64], 'rank_state_sha256': rank_states,
            'status': 'update_export_reload_complete_gpu_resume_evaluation_still_required'}
        for name, row in zip(actor.adapter.FILES[1:], (config, adapter, state), strict=True):
            (self.directory / name).write_text(json.dumps(row))
        actor.adapter._cached_export_identity.cache_clear()
        self.patches = [patch.object(actor, 'HEAD_CONTRACT', None),
            patch.object(check_nonzero_lora, 'expected_shapes', return_value=self.names)]
        for active in self.patches:
            active.start()

    def tearDown(self):
        for active in reversed(self.patches):
            active.stop()
        actor.adapter._cached_export_identity.cache_clear(); self.temp.cleanup()
        self.assertFalse(torch.cuda.is_initialized())

    def configure(self):
        return actor.configure_actual_export(self.directory, 'CPU-iteration-1', 'CPU-updated-alias', self.checkpoint)

    def test_no_export_arguments_means_source_template_and_execution_refused(self):
        template = actor.source_template()
        self.assertIsNone(template['actual_export_identity']); self.assertFalse(template['manifest_created'])
        old = actor._updated_parent_source_v1.actor_argv()
        old[old.index('--port') + 1] = '8038'
        self.assertEqual(template['numeric_actor_argv_without_required_real_adapter'], old)
        self.assertEqual(template['resource_request']['timeout_seconds'], 12000)
        with self.assertRaisesRegex(AssertionError, 'Actual exported policy arguments'):
            actor.build()
        with patch.object(sys, 'argv', [str(Path(actor.__file__)), '--execute']):
            with self.assertRaisesRegex(AssertionError, 'All actual exported'):
                actor.main()

    def test_complete_CPU_export_build_binds_immutable_files_exact_graph_and_alias(self):
        config = self.configure()
        manifest = actor.build()
        self.assertEqual(manifest['current_head_capture'], config)
        self.assertEqual(manifest['actor_argv'][-2:], ['--lora-modules', 'CPU-updated-alias=' + str(self.directory)])
        self.assertEqual(manifest['command'][2], str(actor.ROOT / 'benchmarks/.venv/bin/python'))
        self.assertTrue(manifest['root_verified_actual_update_export_resume_required_before_launch'])
        self.assertFalse(manifest['actual_GPU_resume_verified_by_this_CPU_parent'])
        for name in actor.adapter.FILES:
            self.assertEqual(manifest['source_sha256'][str((self.directory / name).relative_to(actor.ROOT))], actor.sha(self.directory / name))
        self.assertFalse(actor.OUT.exists()); self.assertFalse(actor.TMP.exists())

    def test_changed_rank_checkpoint_or_contract_cannot_prepare_actor(self):
        config = self.configure()
        (self.directory / 'optimizer-rank5.pt').write_bytes(b'changed')
        with self.assertRaises(AssertionError):
            actor.verify_actual_export(config)
        state_path = self.directory / 'training_state.json'
        state = actor.load(state_path); state['contract']['kind'] = 'resum_grpo_training_native_value_v2'
        state_path.write_text(json.dumps(state))
        config = copy.deepcopy(config)
        config['adapter_files_sha256']['training_state.json'] = actor.sha(state_path)
        with self.assertRaises(AssertionError):
            actor.verify_actual_export(config)

    def test_updated_site_orders_adapter_resident_head_then_lifecycle(self):
        with patch.dict('os.environ', {}, clear=True):
            namespace = runpy.run_path(str(actor.SITE / 'sitecustomize.py'))
        tree = namespace['tree']
        calls = [node.value.func.id for node in __import__('ast').walk(tree)
            if isinstance(node, __import__('ast').Expr) and isinstance(node.value, __import__('ast').Call)
            and isinstance(node.value.func, __import__('ast').Name)]
        selected = [name for name in calls if name in ('install_updated_resident', 'install_updated_head', 'install_scheduler_finish')]
        self.assertEqual(selected, ['install_updated_resident', 'install_updated_head', 'install_scheduler_finish'])
        self.assertIs(actor.worker.__globals__, actor.__dict__)
        self.assertIs(actor._updated_base_build.__globals__, actor.__dict__)

    def test_lifecycle_installs_over_actual_updated_resident_callbacks(self):
        self.configure(); manifest = actor.build()
        artifact = self.directory / 'CPU-updated-install'; artifact.mkdir()
        for name in ('imports', 'resident', 'capture'):
            (artifact / name).mkdir(mode=0o700)
        manifest['id'] = artifact.name
        manifest['unit'] = 'grpo-lab-cpu-updated-install.service'
        path = artifact / 'manifest.json'; path.write_text(json.dumps(manifest))
        original_read = Path.read_text
        def read(target, *args, **kwargs):
            return '0::/' + manifest['unit'] + '\n' if target == Path('/proc/self/cgroup') else original_read(target, *args, **kwargs)
        original = {name: getattr(finish.frozen, name) for name in
            ('capture_base_resident', 'capture_after_request', 'before_request', 'after_request_finished')}
        with patch.multiple(finish.frozen, **original), patch.object(resident, 'controls', resident.controls), \
            patch.object(resident, '_export', resident._export), patch.object(finish, '_before', None), \
            patch.object(finish, '_after', None), patch.object(finish, '_artifact', None), \
            patch.object(finish, '_manifest_sha256', None), patch.object(Path, 'read_text', read), \
            patch.dict(os.environ, {'GRPO_LAB_CURRENT_HEAD_MANIFEST': str(path), 'INVOCATION_ID': 'CPU-updated-install',
                'GRPO_LAB_CAPTURE_DIR': str(artifact / 'capture'), 'GRPO_LAB_V2_IMPORT_DIR': str(artifact / 'imports'),
                'GRPO_LAB_V2_RESIDENT_DIR': str(artifact / 'resident')}):
            resident.install()
            self.assertIs(finish.frozen.before_request, resident.before_request)
            self.assertIs(finish.frozen.after_request_finished, resident.after_request_finished)
            finish.install()
            self.assertIs(finish._before, resident.before_request)
            self.assertIs(finish._after, resident.after_request_finished)
            row = actor.load(artifact / 'imports' / f'scheduler-finish-{os.getpid()}.json')
            self.assertEqual(row['original_before']['module'], 'native_current_head_adapter_resident_v1')
            self.assertEqual(row['original_after']['module'], 'native_current_head_adapter_resident_v1')
            self.assertTrue(row['admitted_request_finish_unchanged'])


if __name__ == '__main__':
    unittest.main()
