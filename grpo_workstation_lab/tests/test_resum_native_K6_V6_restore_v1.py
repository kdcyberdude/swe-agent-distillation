"""CPU-only V6 restore/source admission; tiny real AdamW states are not QAT proof."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import torch
import resum_native_K6_restore_only_v2 as restore
import launch_resum_native_K6_restore_parent_v3 as parent
import test_resum_grpo_training_native_value_v4 as fixtures


class V6Restore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized()
        restore.learner.configure_policy_factory('qat_bf16_recomputed_policy_v25')

    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def test_effective_original_mechanics_identity_and_exact_AST_boundaries(self):
        old = restore._V6_restore_source
        self.assertIs(restore.run.__code__, old.run.__code__)
        self.assertIs(restore.initial_native_audit.__code__, old.initial_native_audit.__code__)
        self.assertIs(restore.state_summary.__code__, old.state_summary.__code__)
        self.assertIs(parent.execute.__code__, parent._V6_parent_source.execute.__code__)
        for name in ('run', '_bound_run', 'preflight', 'initial_native_audit', 'state_summary'):
            self.assertIs(getattr(restore, name).__globals__, restore.__dict__)
        self.assertEqual(restore._preflight_changes, dict.fromkeys(restore._preflight_changes, 1))
        self.assertEqual(restore._run_changes, dict.fromkeys(restore._run_changes, 1))
        expected = copy.deepcopy(old._restore_tree)
        for node in ast.walk(expected):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == 'resum_grpo_training_native_value_v4': alias.name = 'resum_grpo_training_native_value_v6'
            if isinstance(node, ast.Dict):
                for index, key in enumerate(node.keys):
                    if isinstance(key, ast.Constant) and key.value == 'updates_completed_unchanged':
                        node.values[index] = ast.parse("metadata['updates_completed']", mode='eval').body
            if isinstance(node, ast.Subscript) and ast.unparse(node) == "metadata['applied_prepared_sha256'][0]":
                node.slice = ast.UnaryOp(op=ast.USub(), operand=ast.Constant(1))
            if isinstance(node, ast.Compare) and ast.unparse(node) == "set(actual_state['optimizer_step_values']) == {1.0}":
                node.comparators[0] = ast.parse("{float(metadata['updates_completed'])}", mode='eval').body
        self.assertEqual(ast.dump(expected, include_attributes=False), ast.dump(restore._run_tree, include_attributes=False))
        text = ast.unparse(restore._run_tree)
        self.assertNotIn('optimizer.step(', text)
        self.assertLess(text.index('preflight(path)'), text.index('torch.cuda.set_device'))
        for fragment in ('frozen_base_before', 'CPU_CUDA_RNG_exact', 'torch.equal(before, after)',
            'actual_state == expected_state', 'restored_adapter == expected_adapter'):
            self.assertIn(fragment, text)

    def test_actual_tiny_BF16_two_update_all6_state_restore_no_extra_step(self):
        learner = restore.learner
        def model():
            module = torch.nn.Module()
            for name in ('q_proj', 'v_proj'):
                projection = torch.nn.Module()
                projection.lora_A = torch.nn.Linear(2, 32, bias=False, dtype=torch.bfloat16)
                projection.lora_B = torch.nn.Linear(32, 2, bias=False, dtype=torch.bfloat16)
                module.add_module(name, projection)
            return module
        def scores(module):
            x = torch.tensor([[.5, -.25]], dtype=torch.bfloat16)
            return sum(getattr(module, name).lora_B(getattr(module, name).lora_A(x))
                for name in ('q_proj', 'v_proj')).float().log_softmax(-1).detach()
        with tempfile.TemporaryDirectory(prefix='CPU_V6_RESTORE_STATE_', dir=LAB / 'experiments') as temp:
            directory = Path(temp)
            original = model(); optimizer = torch.optim.AdamW(original.parameters(), lr=1e-5)
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                sum(parameter.float().square().sum() for parameter in original.parameters()).backward(); optimizer.step()
            checksum = learner.save_adapter(original, directory, learner.BASE)
            for rank in range(6): learner.save_rank_state(optimizer, directory, rank, 'cpu')
            consumed = [hashlib.sha256(('CPU-original-group%d' % number).encode()).hexdigest() for number in (1, 2)]
            states = {str(rank): {name: parent.p.sha(directory / ('%s-rank%d.pt' % (name, rank)))
                for name in ('optimizer', 'rng')} for rank in range(6)}
            source = restore.gate.source_pins()
            metadata = {'contract': learner.CONTRACT, 'source_sha256': source, 'base_sha256': restore.controls.CHECKPOINT_SHA,
                'updates_completed': 2, 'applied_prepared_sha256': consumed, 'source_policy_version': 'native-p1',
                'policy_version': 'native-p2', 'adapter_sha256': checksum, 'rank_state_sha256': states,
                'runtime_contract': {'policy_version': 'native-p1', 'next_policy_version': 'native-p2'},
                'status': 'update_export_reload_complete_gpu_resume_evaluation_still_required'}
            def publish(value): (directory / 'training_state.json').write_text(json.dumps(value))
            publish(metadata)
            restore.checkpoint_identity(metadata, source, learner.CONTRACT, consumed[-1], directory)
            expected = scores(original)
            for rank in range(6):
                resumed = model(); learner.old.resum.load_adapter(resumed, directory)
                before = scores(resumed)
                with torch.no_grad(): resumed.q_proj.lora_B.weight.add_(.125)
                restored_optimizer = torch.optim.AdamW(resumed.parameters(), lr=1e-5)
                with patch.object(torch.optim.AdamW, 'step', side_effect=AssertionError('No restore optimizer step')):
                    learner.restore_resume(resumed, restored_optimizer, directory, rank, 'cpu')
                self.assertTrue(torch.equal(torch.get_rng_state(), torch.load(directory / ('rng-rank%d.pt' % rank), weights_only=True)['cpu']))
                actual = restore.state_summary(restored_optimizer.state_dict())
                saved = restore.state_summary(torch.load(directory / ('optimizer-rank%d.pt' % rank), weights_only=True))
                self.assertEqual(actual, saved); self.assertEqual(set(actual['optimizer_step_values']), {2.})
                self.assertEqual(learner.adapter_checksum(learner.old.resum.adapter_state(resumed)), checksum)
                self.assertTrue(torch.equal(before, expected)); self.assertTrue(torch.equal(scores(resumed), expected))
            for edit in ('missing_rank', 'contract_drift', 'source_drift', 'count', 'consumed', 'V4_relabel'):
                bad = copy.deepcopy(metadata)
                if edit == 'missing_rank': del bad['rank_state_sha256']['5']
                elif edit == 'contract_drift': bad['contract']['zero_variance_optimizer_steps'] = 1
                elif edit == 'source_drift': bad['source_sha256']['CPU_unknown_source.py'] = 'f' * 64
                elif edit == 'count': bad['updates_completed'] = 1
                elif edit == 'consumed': bad['applied_prepared_sha256'][-1] = consumed[0]
                else: bad['contract']['kind'] = 'resum_grpo_training_native_value_v4'
                publish(bad)
                with self.subTest(edit=edit), self.assertRaises(ValueError):
                    restore.checkpoint_identity(bad, source, learner.CONTRACT, consumed[-1], directory)
            publish(metadata)
            (directory / 'rng-rank5.pt').write_bytes(b'CORRUPT_CPU_FIXTURE')
            with self.assertRaisesRegex(ValueError, 'state changed'):
                restore.checkpoint_identity(metadata, source, learner.CONTRACT, consumed[-1], directory)

    def test_original_all_call_audit_omission_mean_and_max_refusals(self):
        fixture = fixtures.StablePolicyTraining()
        temporary = tempfile.TemporaryDirectory
        with patch.object(tempfile, 'TemporaryDirectory', side_effect=lambda **kw:
            temporary(dir=LAB / 'experiments', prefix='CPU_V6_AUDIT_', **kw)): fixture.setUp()
        try:
            learner = restore.learner
            for record in fixture.records: record.update(policy_version='native-p1', policy_checkpoint='b' * 64)
            fixture.path.write_text(json.dumps(fixture.records))
            rollouts = learner.validate_rollouts(fixture.path, 'native-p1', 'a' * 64, 32768)
            source, runtime = restore.gate.source_pins(), {'CPU_schema_fixture_only': True}
            def audit(shift_all=0., shift_first=0., omit=False):
                pins, links, differences = {}, {}, []
                for rank, rollout in enumerate(rollouts):
                    rows = []
                    for index, segment in enumerate(rollout.segments):
                        positions = [i for i, active in enumerate(segment.action_mask) if active]
                        behavior = torch.tensor([segment.old_logprobs[i] for i in positions], dtype=torch.float32)
                        current = behavior + shift_all
                        if rank == 0 and index == 0: current[0] += shift_first
                        differences.extend((current - behavior).abs().double().tolist())
                        rows.append({'rollout_id': rollout.rollout_id, 'segment_index': index,
                            'resum_segment_index': segment.resum_segment_index, 'positions': positions,
                            'behavior_logprobs': behavior.tolist(), 'current_logprobs': current.tolist()})
                    if omit and rank == 0: rows.pop()
                    path = fixture.directory / ('audit-rank%d.json' % rank)
                    path.write_text(json.dumps({'kind': 'resum_grpo_native_current_all_action_audit_rank_v1', 'rank': rank,
                        'source_sha256': source, 'runtime_contract': runtime, 'raw_segments': rows}))
                    links[str(rank)] = {'path': str(path), 'sha256': parent.p.sha(path)}
                    pins[str(path.relative_to(parent.R))] = parent.p.sha(path)
                parity = {'kind': 'resum_grpo_native_current_all_action_audit_v1', 'strict_native_current_behavior_parity_passed': True,
                    'mean_limit': .02, 'max_limit': .1, 'audit_receipts': links, 'calls': learner._GROUP['calls'],
                    'actions': learner._GROUP['actions'], 'nonempty_compaction_intervals': learner._GROUP['interval_count'],
                    'mean_abs_error': sum(differences) / len(differences), 'max_abs_error': max(differences)}
                return parity, pins
            parity, pins = audit(.001)
            restore.initial_native_audit(parity, {'runtime_contract': runtime}, source, pins, rollouts)
            self.assertEqual((parity['calls'], parity['actions']), (18, 51))
            for arguments in ({'omit': True}, {'shift_all': .03}, {'shift_first': .21}):
                parity, pins = audit(**arguments)
                with self.assertRaisesRegex(ValueError, 'Every original'):
                    restore.initial_native_audit(parity, {'runtime_contract': runtime}, source, pins, rollouts)
        finally: fixture.tearDown()

    def test_mandatory_source_admission_and_CUDA_initialization_refusal(self):
        with patch.object(restore, '_admitted_preflight', side_effect=AssertionError('Must not reach preflight')):
            with patch.object(torch.cuda, 'is_initialized', return_value=True), self.assertRaisesRegex(ValueError, 'precede CUDA'):
                restore.preflight('CPU-only-invalid-manifest')
        with patch.object(restore.native, 'checked', return_value={'kind': 'wrong'}), self.assertRaises((KeyError, ValueError)):
            restore.restore_source_gate({'restore_CPU_candidate': {'path': str(restore.RESTORE_PACKET), 'sha256': 'x'}})
        with patch.object(torch.cuda, 'set_device', side_effect=AssertionError('No CUDA')), self.assertRaises(FileNotFoundError):
            restore.run(LAB / 'experiments/CPU_MISSING_V6_RESTORE/manifest.json')

    def test_parent_dry_keeps_original_resource_bounds_and_explicit_final_scope(self):
        manifest, ready = parent.build(SimpleNamespace(update=None, execute=False))
        self.assertIsNone(manifest); self.assertEqual(ready['optimizer_steps'], 0)
        self.assertEqual((ready['RAM_bound_GiB'], ready['cpu_threads'], ready['timeout_seconds'], ready['master_port']), (192, 24, 1800, 29803))
        self.assertEqual(ready['physical_gpu_indices'], list(range(6)))
        self.assertFalse(ready['new_native_current_audit_or_native_exact_backward_claim'])
        with self.assertRaises((ValueError, RuntimeError)): parent.build(SimpleNamespace(update=None, execute=True))

    def test_mandatory_review_contract_before_existing_model_and_cycle_guards(self):
        source = {'CPU_fixture_source_only': 'a' * 64}
        candidate_spec = {'path': str(restore.RESTORE_PACKET), 'sha256': 'b' * 64}
        review_spec = {'path': 'CPU_independent_review_fixture', 'sha256': 'c' * 64}
        candidate = {'kind': 'resum_native_K6_V6_restore_v1_CPU_candidate', 'CPU_checks_status': 'pass',
            'CUDA_initialized': False, 'source_sha256': source}
        review = {'kind': 'resum_native_K6_V6_restore_v1_independent_source_review', 'status': 'pass',
            'independent_review': True, 'source_sha256': source, 'reviewed_packet': candidate_spec}
        manifest = {'restore_CPU_candidate': candidate_spec, 'independent_restore_source_review': review_spec,
            'source_sha256': source, 'independent_V6_source_review': 'CPU_existing_V6_review', 'first_actual_cycle': 'CPU_existing_cycle'}
        def exercise(saved_review):
            with patch.object(restore.native, 'checked', side_effect=[candidate, saved_review]), \
                    patch.object(restore.gate, 'current_model') as model, patch.object(restore.gate, 'launch_review') as chain, \
                    patch.object(restore.gate, 'first_cycle_gate') as cycle:
                restore.restore_source_gate(manifest)
                model.assert_called_once(); chain.assert_called_once_with(manifest['independent_V6_source_review'])
                cycle.assert_called_once_with(manifest['first_actual_cycle'])
        exercise(review)
        for fields in ({'independent_review': False}, {'status': 'failed'}, {'source_sha256': {}},
            {'kind': 'PP1_three_actor_K6_v1_independent_source_review'}, {'reviewed_packet': {**candidate_spec, 'sha256': 'd' * 64}}):
            with self.subTest(fields=fields), self.assertRaises(ValueError): exercise({**review, **fields})

    def test_original_actual_input_reader_only_registry_namespace_changes(self):
        import inspect
        expected = ast.parse(inspect.getsource(parent._V6_parent_source.actual_inputs))
        for node in ast.walk(expected):
            if isinstance(node, ast.Constant) and node.value == 'resum_grpo_training_native_value_admissions_v4':
                node.value = 'resum_grpo_training_native_value_admissions_v6'
        self.assertEqual(ast.dump(expected, include_attributes=False), ast.dump(parent._inputs_tree, include_attributes=False))
        self.assertIs(parent.actual_inputs.__globals__, parent.__dict__)
        self.assertEqual(parent.update.REGISTRY.name, 'resum_grpo_training_native_value_admissions_v6.json')
        self.assertEqual(parent.WORKER, Path(restore.__file__))


if __name__ == '__main__': unittest.main()
