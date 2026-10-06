"""CPU migration checks; mocked native witnesses do not qualify an actor."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import resum_grpo_training_native_value_v4 as frozen
import resum_grpo_training_native_value_v5 as learner
import prepare_native_current_head_values_v4 as producer
import native_current_policy_geometry_dispatch_v1 as dispatch
import single5090_native_policy_verify_v1 as pp1_verify
import native_current_head_policy_verify_v1 as pp3_verify
import native_value_V4_PP1_resume_compatibility_v1 as compatibility
import fresh_grounded_K6_capture_PP1_v1 as capture
import fresh_grounded_K6_group_entry_PP1_task5_24_v1 as entry
import fresh_grounded_K6_capture_runner_v1 as old_capture
import fresh_grounded_K6_group_entry_task5_24_v1 as old_entry
import test_resum_grpo_training_native_value_v2 as prior


def rebind(function):
    return FunctionType(function.__code__, {**function.__globals__, 'learner': learner})


def pp1_binding(binding):
    return {**binding, 'schema_version': 2,
        'native_policy_geometry': copy.deepcopy(dispatch.pp1.GEOMETRY),
        'acting': {**binding['acting'], 'workers': [binding['acting']['workers'][0]]}}


class PP1Migration(unittest.TestCase):
    _set_up = rebind(prior.IndependentHeadTraining.setUp)
    _tear_down = rebind(prior.IndependentHeadTraining.tearDown)
    proof = rebind(prior.IndependentHeadTraining.proof)
    capture_provenance = rebind(prior.IndependentHeadTraining.capture_provenance)
    test_analytic_native_surrogate_gradient_unchanged = rebind(
        prior.fixtures.NativeValueTraining.test_unequal_intervals_use_native_ratios_and_independent_analytic_gradient)
    test_zero_variance_cli_reads_no_native_model_or_optimizer = rebind(
        prior.IndependentHeadTraining.test_zero_variance_cli_needs_no_native_file_model_or_admission)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory
        with patch.object(tempfile, 'TemporaryDirectory', side_effect=lambda **kw:
                temporary(dir=LAB / 'experiments', prefix='CPU_PP1_MIGRATION_', **kw)):
            self._set_up()
        self.extra_before = learner._RESUME_COMPATIBILITY
        self.native_before = getattr(learner, '_PREPARATION_NATIVE', None)
        self.old_contract = dict(frozen.CONTRACT)
        learner.configure_policy_factory(learner.POLICY_FACTORIES[0])
        learner._RESUME_COMPATIBILITY = None

    def tearDown(self):
        learner._RESUME_COMPATIBILITY = self.extra_before
        if self.native_before is None:
            learner.__dict__.pop('_PREPARATION_NATIVE', None)
        else:
            learner._PREPARATION_NATIVE = self.native_before
        frozen.configure_policy_factory(self.old_contract['policy_factory'])
        self._tear_down()
        self.assertFalse(torch.cuda.is_initialized())

    def verified(self, binding, case, http):
        return {**prior.IndependentHeadTraining.verified(self, binding, case, http),
            'verified_policy': dict(binding['policy']), 'current_policy_identity_verified': True}

    def test_dispatch_preserves_PP3_and_requires_explicit_all60_PP1(self):
        _, proof, _ = self.proof()
        old, new = proof['binding'], pp1_binding(proof['binding'])
        self.assertIs(dispatch.validate_binding(old), old)
        self.assertIs(dispatch.validate_binding(new), new)
        for binding in ({**old, 'schema_version': True}, {**old, 'schema_version': 3},
                        {**old, 'native_policy_geometry': dispatch.pp1.GEOMETRY},
                        {**new, 'acting': old['acting']}, {**new, 'native_policy_geometry': {}}):
            with self.assertRaises(ValueError): dispatch.validate_binding(binding)
        case, http, body, response = object(), object(), object(), object()
        with (patch.object(pp3_verify, 'verify_call', return_value='PP3') as old_call,
              patch.object(pp1_verify, 'verify_call', return_value='PP1') as new_call,
              patch.object(dispatch.pp3, 'native_join', return_value='old-join') as old_join,
              patch.object(pp1_verify, 'native_join', return_value='new-join') as new_join):
            self.assertEqual(dispatch.verify_call(old, case, http), 'PP3')
            self.assertEqual(dispatch.verify_call(new, case, http), 'PP1')
            self.assertEqual(dispatch.native_join(old, body, response), 'old-join')
            self.assertEqual(dispatch.native_join(new, body, response), 'new-join')
        old_call.assert_called_once_with(old, case, http)
        new_call.assert_called_once_with(new, case, http)
        old_join.assert_called_once_with(old, body, response)
        new_join.assert_called_once_with(new, body, response)

    def test_PP1_all_original_calls_feed_strict_audit_and_refuse_missing_or_reused(self):
        group, proof, path = self.proof()
        proof['binding'] = pp1_binding(proof['binding'])
        path.write_text(json.dumps(proof))
        with patch.object(pp1_verify, 'verify_call', side_effect=self.verified) as verifier:
            learner.verify_native_values(path)
        self.assertEqual(verifier.call_count, group['total_raw_agent_calls'])
        self.assertEqual(sum(map(len, learner._NATIVE_VALUES.values())), group['total_raw_agent_actions'])
        self.assertNotEqual(learner._NATIVE_VALUES[('attempt-0', 0)], [999.])
        schedule = [(r, s, 0., True) for r in self.rollouts for s in r.segments]
        with patch.object(learner.old.resum, 'adapter_state', side_effect=self.state):
            self.assertTrue(learner.audit_rollout_parity(self.policy, schedule, 'cpu')
                ['strict_native_current_behavior_parity_passed'])
        learner._NATIVE_VALUES[('attempt-0', 0)][0] += .2
        learner._AUDIT_DIRECTORY = self.directory / 'bad-audit'
        with (patch.object(learner.old.resum, 'adapter_state', side_effect=self.state),
              self.assertRaisesRegex(RuntimeError, 'policy parity failed')):
            learner.audit_rollout_parity(self.policy, schedule, 'cpu')
        with (patch.object(pp1_verify, 'verify_call', side_effect=lambda *args:
              {**self.verified(*args), 'response_id': 'reused'}), self.assertRaisesRegex(ValueError, 'every original|Every original')):
            learner.verify_native_values(path)
        proof['cases'].pop()
        path.write_text(json.dumps(proof))
        with self.assertRaisesRegex(ValueError, 'all calls'): learner.verify_native_values(path)

    def test_PP1_producer_preserves_each_original_HTTP_body_and_updated_identity(self):
        for row in self.records:
            row.update(policy_version='iteration-1', policy_checkpoint='b' * 64)
        self.path.write_text(json.dumps(self.records))
        group, provenance, binding_path = self.capture_provenance()
        group.update(policy_version='iteration-1', checkpoint_id='b' * 64)
        group_path = self.directory / 'complete_group_binding_v1.json'
        group_path.write_text(json.dumps(group))
        proof = json.loads(provenance.read_text())
        proof['complete_group_binding']['sha256'] = learner.old.file_sha256(group_path)
        provenance.write_text(json.dumps(proof))
        binding = pp1_binding(json.loads(binding_path.read_text()))
        binding['policy'] = {'version': 'iteration-1', 'alias': 'CPU-updated', 'checkpoint': 'b' * 64}
        binding_path.write_text(json.dumps(binding))
        with patch.object(pp1_verify, 'verify_call', side_effect=self.verified):
            result = producer.prepare(provenance, binding_path)
        artifact = json.loads(Path(result['path']).read_text())
        self.assertEqual(artifact['binding'], binding)
        self.assertEqual(artifact['policy_checkpoint'], 'b' * 64)
        self.assertEqual(len(artifact['cases']), group['total_raw_agent_calls'])
        self.assertFalse(result['optimizer_admission'])
        for case, item in zip(group['all_agent_cases'], artifact['cases']):
            http = learner.checked_link(item['actual_HTTP'])
            self.assertEqual(http['request_body_sha256'], case['native_join']['raw_request_sha256'])
            self.assertEqual(http['response_body_sha256'], case['native_join']['raw_response_sha256'])
            self.assertEqual(http['original_HTTP_stream']['sha256'],
                learner.old.file_sha256(Path(http['original_HTTP_stream']['path'])))

    def test_namespace_and_unchanged_objective_step_restore_and_capture_controls(self):
        compatibility.contract_delta({**frozen.CONTRACT}, learner.CONTRACT)
        for name in ('paper_segment_loss', 'native_surrogate_value', 'backward_segment',
                     'guarded_optimizer_step', 'save_adapter', 'restore_resume', '_update',
                     'verify_native_values', '_native_head_parser_impl', 'audit_rollout_parity'):
            self.assertIs(getattr(learner, name).__globals__, learner.__dict__, name)
            self.assertEqual(getattr(learner, name).__code__, getattr(frozen, name).__code__, name)
        self.assertEqual(learner.CONTRACT['steps_per_fresh_complete_group'], 1)
        self.assertFalse(learner.CONTRACT['same_group_reuse'])
        self.assertEqual(learner.CONTRACT['native_policy_binding_schemas'], [1, 2])
        self.assertEqual(learner.independent_head_values.__code__.co_code,
            frozen.independent_head_values.__code__.co_code)
        self.assertEqual(learner.independent_head_values.__code__.co_consts,
            frozen.independent_head_values.__code__.co_consts)
        self.assertEqual(learner.independent_head_values.__code__.co_names,
            tuple('native_current_policy_geometry_dispatch_v1' if name == 'native_current_head_policy_verify_v1'
                else name for name in frozen.independent_head_values.__code__.co_names))
        self.assertIs(producer.learner, learner)
        self.assertIs(producer.prepare.__globals__, producer.__dict__)
        for successor, original, global_name in ((capture, old_capture, 'common'), (entry, old_entry, 'c')):
            self.assertIs(getattr(successor, global_name), dispatch)
            for name, value in original.__dict__.items():
                if isinstance(value, FunctionType) and value.__globals__ is original.__dict__:
                    bound = getattr(successor, name)
                    self.assertEqual(bound.__code__, value.__code__, name)
                    self.assertEqual(bound.__kwdefaults__, value.__kwdefaults__, name)
                    self.assertIs(bound.__globals__, successor.__dict__, name)

    def test_real_CPU_V4_export_explicit_compatibility_restores_all_six_without_step(self):
        def policy():
            result = torch.nn.Module()
            for name in ('q_proj', 'v_proj'):
                projection = torch.nn.Module()
                projection.lora_A = torch.nn.Linear(2, 32, bias=False, dtype=torch.bfloat16)
                projection.lora_B = torch.nn.Linear(32, 2, bias=False, dtype=torch.bfloat16)
                result.add_module(name, projection)
            return result
        original = policy()
        optimizer = torch.optim.AdamW(original.parameters(), lr=1e-5)
        sum(p.float().square().sum() for p in original.parameters()).backward()
        optimizer.step()
        output = self.directory / 'CPU-V4-export'
        adapter_sha = frozen.save_adapter(original, output, frozen.BASE)
        rank_states = {str(rank): frozen.save_rank_state(optimizer, output, rank, 'cpu') for rank in range(6)}
        group, proof, native_path = self.proof()
        proof['density_basis'] = learner.HEAD_MODE
        native_path.write_text(json.dumps(proof))
        frozen.configure_policy_factory(learner.POLICY_FACTORIES[0])
        metadata = {'contract': frozen.CONTRACT, 'base_sha256': 'a' * 64,
            'policy_version': 'iteration-1', 'adapter_sha256': adapter_sha,
            'applied_prepared_sha256': [learner.old.file_sha256(self.path)], 'updates_completed': 1,
            'source_sha256': json.loads(frozen.SOURCE_RECORD.read_text())['source_sha256'],
            'rank_state_sha256': rank_states, 'runtime_contract': {**frozen.CONTRACT, 'policy_version': 'base',
                'next_policy_version': 'iteration-1',
                'prepared_sha256': learner.old.file_sha256(self.path),
                'native_current_values_path': str(native_path), 'native_current_values_sha256': learner.old.file_sha256(native_path),
                'acting_calls': group['total_raw_agent_calls'], 'action_tokens': group['total_raw_agent_actions']}}
        state = output / 'training_state.json'
        state.write_text(json.dumps(metadata))
        source_record = self.directory / 'CPU-successor-source.json'
        source_record.write_text(json.dumps({'kind': 'resum_grpo_training_native_value_v5_PP1_CPU_candidate',
            'CPU_checks_status': 'pass', 'CUDA_initialized': False, 'source_sha256': {
                str(Path(learner.__file__).relative_to(learner.ROOT)): learner.old.file_sha256(Path(learner.__file__))}}))
        receipt = self.directory / 'explicit-V4-compatibility.json'
        before = {path.name: learner.old.file_sha256(path) for path in output.iterdir()}
        with patch.object(learner, 'SOURCE_RECORD', source_record):
            row = compatibility.make_compatibility(output, source_record)
            receipt.write_text(json.dumps(row))
            self.assertEqual(row['original_PP3_proof']['acting_pp_ranks'], [0, 1, 2])
            self.assertFalse(row['new_PP1_native_runtime_qualified'])
            self.assertEqual(row['optimizer_steps'], 0)
            with self.assertRaisesRegex(ValueError, 'explicit --resume-compatibility'):
                learner.verify_resume(output, 'iteration-1', adapter_sha, 'a' * 64, 'b' * 64)
            learner._RESUME_COMPATIBILITY = receipt
            self.assertEqual(learner.verify_resume(output, 'iteration-1', adapter_sha, 'a' * 64, 'b' * 64), metadata)
            with self.assertRaisesRegex(ValueError, 'already-consumed'):
                learner.verify_resume(output, 'iteration-1', adapter_sha, 'a' * 64, metadata['applied_prepared_sha256'][0])
            changed = copy.deepcopy(metadata)
            changed['runtime_contract']['next_policy_version'] = 'changed'
            with self.assertRaisesRegex(ValueError, 'Every original PP3'):
                compatibility.original_pp3_proof(changed)
            for rank in range(6):
                restored = policy()
                loaded_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-5)
                learner.restore_resume(restored, loaded_optimizer, output, rank, 'cpu')
                for name, tensor in original.state_dict().items():
                    self.assertTrue(torch.equal(tensor, restored.state_dict()[name]))
                for saved, loaded in zip(optimizer.state.values(), loaded_optimizer.state.values()):
                    for name, tensor in saved.items(): self.assertTrue(torch.equal(tensor, loaded[name]))
                    self.assertEqual(int(loaded['step']), 1)
                rng = torch.load(output / f'rng-rank{rank}.pt', weights_only=True)['cpu']
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            bad_contract = {**metadata['contract'], 'steps_per_fresh_complete_group': 2}
            with self.assertRaisesRegex(ValueError, 'Only explicit'):
                compatibility.contract_delta(bad_contract, learner.CONTRACT)
            rank5 = output / 'rng-rank5.pt'
            raw = rank5.read_bytes(); rank5.write_bytes(raw + b'changed')
            with self.assertRaisesRegex(ValueError, 'optimizer/RNG state changed'):
                compatibility.verify_compatibility(receipt, output, learner.CONTRACT, source_record)
            rank5.write_bytes(raw)
        self.assertEqual(before, {path.name: learner.old.file_sha256(path) for path in output.iterdir()})


if __name__ == '__main__': unittest.main()
