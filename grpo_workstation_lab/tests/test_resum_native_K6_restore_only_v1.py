"""CPU checks for final-V4 restore routing, real state reload and all-call gates."""
import copy
import inspect
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G / 'adapters'), str(G / 'orchestration'), str(G / 'tests')]
import resum_native_K6_restore_only_v1 as restore
import launch_resum_native_K6_restore_parent_v1 as parent
import resum_grpo_training_native_value_v4 as learner
import test_resum_grpo_training_native_value_v4 as fixtures


class FirstNativeRestore(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.StablePolicyTraining()
        self.fixture.setUp()
        self.cuda_before = torch.cuda.is_initialized()

    def tearDown(self):
        self.fixture.tearDown()
        self.assertEqual(torch.cuda.is_initialized(), self.cuda_before)

    def test_final_namespace_zero_step_and_pending_parent(self):
        for name in ('run', '_bound_run', 'preflight', 'checkpoint_identity', 'state_summary'):
            self.assertIs(getattr(restore, name).__globals__, restore.__dict__)
        self.assertIs(restore.learner, learner)
        self.assertEqual(restore.SOURCE_RECORD, learner.SOURCE_RECORD)
        self.assertEqual(restore._restore_changes, dict.fromkeys(('learner', 'frozen_before', 'frozen_after', 'scope'), 1))
        text = inspect.getsource(restore._native_restore_source_v1._bound_run)
        self.assertNotIn('optimizer.step(', text)
        learner.configure_policy_factory('qat_bf16_recomputed_policy_v25')
        args = SimpleNamespace(update=None, execute=False, id='RESUMNATIVEK6RESTORE1')
        manifest, ready = parent.build(args)
        self.assertIsNone(manifest)
        self.assertEqual(ready['optimizer_steps'], 0)
        self.assertEqual(ready['master_port'], 29799)
        self.assertEqual(ready['physical_gpu_indices'], list(range(6)))
        self.assertFalse(ready['custom_forward_native_actor_parity_claim'])

    def test_real_bf16_all_six_AdamW_RNG_perturb_restore_scores(self):
        def policy():
            module = torch.nn.Module()
            for name in ('q_proj', 'v_proj'):
                projection = torch.nn.Module()
                projection.lora_A = torch.nn.Linear(2, 32, bias=False, dtype=torch.bfloat16)
                projection.lora_B = torch.nn.Linear(32, 2, bias=False, dtype=torch.bfloat16)
                module.add_module(name, projection)
            return module
        def scores(module):
            x = torch.tensor([[.5, -.25]], dtype=torch.bfloat16)
            logits = sum(getattr(module, name).lora_B(getattr(module, name).lora_A(x)) for name in ('q_proj', 'v_proj'))
            return logits.float().log_softmax(-1)[0, [0, 1]].detach()
        original = policy()
        optimizer = torch.optim.AdamW(original.parameters(), lr=1e-5)
        sum(p.float().square().sum() for p in original.parameters()).backward()
        optimizer.step()
        export = self.fixture.directory / 'CPU-real-native-export'
        checksum = learner.save_adapter(original, export, learner.BASE)
        for rank in range(6):
            learner.save_rank_state(optimizer, export, rank, 'cpu')
        expected = scores(original)
        for rank in range(6):
            resumed = policy()
            learner.old.resum.load_adapter(resumed, export)
            self.assertTrue(torch.equal(scores(resumed), expected))
            with torch.no_grad():
                resumed.q_proj.lora_B.weight.add_(.125)
            self.assertNotEqual(learner.adapter_checksum(learner.old.resum.adapter_state(resumed)), checksum)
            restored_optimizer = torch.optim.AdamW(resumed.parameters(), lr=1e-5)
            with patch.object(torch.optim.AdamW, 'step', side_effect=AssertionError('extra optimizer step')):
                learner.restore_resume(resumed, restored_optimizer, export, rank, 'cpu')
            saved_rng = torch.load(export / f'rng-rank{rank}.pt', weights_only=True)
            self.assertTrue(torch.equal(torch.get_rng_state(), saved_rng['cpu']))
            actual = restore.state_summary(restored_optimizer.state_dict())
            saved = restore.state_summary(torch.load(export / f'optimizer-rank{rank}.pt', weights_only=True))
            self.assertEqual(actual, saved)
            self.assertEqual(set(actual['optimizer_step_values']), {1.})
            self.assertEqual(learner.adapter_checksum(learner.old.resum.adapter_state(resumed)), checksum)
            self.assertTrue(torch.equal(scores(resumed), expected))

    def test_complete_actual_schema_checks_all_original_actions_and_admission(self):
        learner.configure_policy_factory('qat_bf16_recomputed_policy_v25')
        source = json.loads(learner.SOURCE_RECORD.read_text())['source_sha256']
        with tempfile.TemporaryDirectory(dir=G / 'experiments', prefix='CPU_NATIVE_RESTORE_') as directory:
            base = Path(directory)
            export = base / 'updated'; export.mkdir()
            restore_dir = base / 'RESUMNATIVEK6RESTORE1'; restore_dir.mkdir()
            def write(path, obj):
                path.write_text(json.dumps(obj))
                return {'path': str(path), 'sha256': parent.p.sha(path)}
            prepared = base / 'prepared.json'; prepared.write_text(json.dumps(self.fixture.records))
            rollouts = learner.validate_rollouts(prepared, 'base', 'a' * 64, 32768)
            provenance = base / 'provenance.json'; provenance.write_text('{}')
            native = base / 'native.json'; native.write_text('{}')
            runtime = {'kind': 'resum_grpo_training_native_value_v4', 'prepared_sha256': parent.p.sha(prepared),
                'provenance_sha256': parent.p.sha(provenance), 'next_policy_version': 'native-p1',
                'maximum_segment_tokens': 32768, 'policy_factory': 'qat_bf16_recomputed_policy_v25'}
            differences, links, rows_by_rank = [], {}, []
            for rank, rollout in enumerate(rollouts):
                rows = []
                for index, segment in enumerate(rollout.segments):
                    positions = [i for i, active in enumerate(segment.action_mask) if active]
                    behavior = torch.tensor([segment.old_logprobs[i] for i in positions], dtype=torch.float32)
                    current = behavior + .001
                    differences.extend((current - behavior).abs().double().tolist())
                    rows.append({'rollout_id': rollout.rollout_id, 'segment_index': index,
                        'resum_segment_index': segment.resum_segment_index, 'positions': positions,
                        'behavior_logprobs': behavior.tolist(), 'current_logprobs': current.tolist()})
                rows_by_rank.append(rows)
                links[str(rank)] = write(base / f'audit-rank{rank}.json', {
                    'kind': 'resum_grpo_native_current_all_action_audit_rank_v1', 'rank': rank,
                    'source_sha256': source, 'runtime_contract': runtime, 'raw_segments': rows})
            parity = {'kind': 'resum_grpo_native_current_all_action_audit_v1',
                'strict_native_current_behavior_parity_passed': True, 'mean_limit': .02, 'max_limit': .1,
                'audit_receipts': links, 'calls': learner._GROUP['calls'], 'actions': learner._GROUP['actions'],
                'nonempty_compaction_intervals': learner._GROUP['interval_count'],
                'mean_abs_error': sum(differences) / len(differences), 'max_abs_error': max(differences)}
            states = {}
            for rank in range(6):
                states[str(rank)] = {}
                for name in ('optimizer', 'rng'):
                    path = export / f'{name}-rank{rank}.pt'; path.write_bytes(b'CPU-schema-state')
                    states[str(rank)][name] = parent.p.sha(path)
                write(export / f'update-rank{rank}.json', {'rank': rank, 'optimizer_steps': 1,
                    'adapter_sha256': 'b' * 64, 'source_sha256': source, 'contract': learner.CONTRACT,
                    'runtime_contract': runtime, 'invocation_id': 'c' * 32, 'parity': parity})
            metadata = {'contract': learner.CONTRACT, 'source_sha256': source, 'base_sha256': 'a' * 64,
                'updates_completed': 1, 'applied_prepared_sha256': [parent.p.sha(prepared)],
                'source_policy_version': 'base', 'policy_version': 'native-p1', 'adapter_sha256': 'b' * 64,
                'rank_state_sha256': states, 'runtime_contract': runtime,
                'status': 'update_export_reload_complete_gpu_resume_evaluation_still_required'}
            write(export / 'training_state.json', metadata)
            write(export / 'adapter_config.json', {'r': 32, 'lora_alpha': 64, 'lora_dropout': 0,
                'target_modules': ['q_proj', 'v_proj'], 'base_model_name_or_path': str(learner.BASE)})
            write(export / 'adapter_manifest.json', {'adapter_dtype': 'bfloat16'})
            (export / 'adapter_model.safetensors').write_bytes(b'CPU-schema-only-not-real-adapter')
            execution_review = write(base / 'review.json', {'kind': 'resum_grpo_training_native_value_v4_source_review',
                'status': 'pass', 'source_sha256': source, 'runtime_contract': runtime})
            prerequisites = {key: write(base / (key + '.json'), {'CPU_schema_fixture': True})
                for key in ('tiled_cuda', 'backward32k', 'native_current_values', 'resources')}
            original_manifest = write(base / 'manifest.json', {'runtime_contract': runtime, 'command': [
                '--rollouts', str(prepared), '--provenance', str(provenance), '--native-current-values', str(native),
                '--output', str(export)]})
            for name in ('parent_owned_v1.json', 'parent_admission_v1.json', 'parent_worker_release_v1.json'):
                write(base / name, {'CPU_schema_fixture': True})
            registry_path = base / 'registry.json'
            registry = {'kind': 'resum_grpo_training_native_value_admissions_v4', 'admissions': {str(export): {
                'status': 'approved', 'source_sha256': source, 'runtime_contract': runtime,
                'invocation_id': 'c' * 32, 'prerequisites': prerequisites, 'independent_review': execution_review,
                'launcher_manifest_path': original_manifest['path'], 'launcher_manifest_sha256': original_manifest['sha256']}}}
            write(registry_path, registry)
            pins = {**source, str(learner.SOURCE_RECORD.relative_to(parent.R)): parent.p.sha(learner.SOURCE_RECORD),
                str(Path(restore.__file__).relative_to(parent.R)): parent.p.sha(Path(restore.__file__))}
            with patch.object(parent.update, 'REGISTRY', registry_path):
                self.assertEqual(parent.actual_inputs(export, pins), (prepared, provenance))
            manifest = {'kind': 'resum_native_K6_restore_parent_v1', 'id': restore_dir.name,
                'unit': 'grpo-lab-' + restore_dir.name.lower() + '.service', 'source_sha256': pins,
                'update_dir': str(export), 'prepared_rollouts': str(prepared), 'prepared_provenance': str(provenance),
                'original_update_registry': str(registry_path), 'current_model_identity': {'CPU_fixture': True},
                'root_restore_evaluation_authorized': True, 'optimizer_steps': 0, 'optimizer_admission': False}
            manifest_path = restore_dir / 'manifest.json'; write(manifest_path, manifest)
            with (patch.object(restore.native, 'checkpoint_gate', return_value={'CPU_fixture': True}),
                patch.object(restore.controls, 'CHECKPOINT_SHA', 'a' * 64),
                patch.object(learner, 'verify_preparation', return_value={'CPU_reused_preparation_gate': True}),
                patch.object(learner.old.resum, 'verify_adapter_manifest', return_value=True)):
                checked, loaded, segment = restore.preflight(manifest_path)
                self.assertEqual(loaded, metadata)
                self.assertEqual(segment.input_ids, rollouts[0].segments[0].input_ids)
                bad = copy.deepcopy(parity)
                bad['calls'] -= 1
                with self.assertRaisesRegex(ValueError, 'Every original'):
                    restore.initial_native_audit(bad, metadata, source, pins, rollouts)
                failed = copy.deepcopy(registry)
                links = failed['admissions'][str(export)]['prerequisites']
                links['natural_policy_parity'] = links.pop('native_current_values')
                write(registry_path, failed)
                pins[str(registry_path.relative_to(parent.R))] = parent.p.sha(registry_path)
                write(manifest_path, manifest)
                with self.assertRaisesRegex(ValueError, 'prerequisites differ'):
                    restore.preflight(manifest_path)
                write(registry_path, registry)
                pins[str(registry_path.relative_to(parent.R))] = parent.p.sha(registry_path)
                # Keep a failed rollout's call in scope: omission is rejected.
                row = json.loads((base / 'audit-rank0.json').read_text())
                row['raw_segments'].pop()
                write(base / 'audit-rank0.json', row)
                pins[str((base / 'audit-rank0.json').relative_to(parent.R))] = parent.p.sha(base / 'audit-rank0.json')
                bad = copy.deepcopy(parity)
                bad['audit_receipts']['0']['sha256'] = parent.p.sha(base / 'audit-rank0.json')
                with self.assertRaisesRegex(ValueError, 'Every original'):
                    restore.initial_native_audit(bad, metadata, source, pins, rollouts)


if __name__ == '__main__':
    unittest.main()
