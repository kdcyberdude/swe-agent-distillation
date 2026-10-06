"""Final policy dispatch gates; prior objective/state checks remain source-bound."""
import json
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import resum_grpo_training_native_value_v4 as learner
import prepare_native_current_head_values_v3 as producer
import test_resum_grpo_training_native_value_v2 as prior


class StablePolicyTraining(unittest.TestCase):
    setUp = FunctionType(prior.IndependentHeadTraining.setUp.__code__,
        {**prior.IndependentHeadTraining.setUp.__globals__, 'learner': learner})
    tearDown = FunctionType(prior.IndependentHeadTraining.tearDown.__code__,
        {**prior.IndependentHeadTraining.tearDown.__globals__, 'learner': learner})
    proof = FunctionType(prior.IndependentHeadTraining.proof.__code__,
        {**prior.IndependentHeadTraining.proof.__globals__, 'learner': learner})
    capture_provenance = FunctionType(prior.IndependentHeadTraining.capture_provenance.__code__,
        {**prior.IndependentHeadTraining.capture_provenance.__globals__, 'learner': learner})
    test_actual_cpu_export_resume_uses_successor_contract_and_source = FunctionType(
        prior.fixtures.NativeValueTraining.test_actual_cpu_export_resume_uses_successor_contract_and_source.__code__,
        {**prior.fixtures.__dict__, 'learner': learner})

    def verified(self, binding, case, http):
        return {**prior.IndependentHeadTraining.verified(self, binding, case, http),
            'verified_policy': dict(binding['policy']), 'current_policy_identity_verified': True}

    def test_base_and_updated_require_exact_typed_actual_policy_witness(self):
        group, proof, path = self.proof()
        for policy in (proof['binding']['policy'], {'version': 'iteration-1', 'alias': 'CPU-updated', 'checkpoint': 'b' * 64}):
            binding = {**proof['binding'], 'policy': policy}
            with patch.dict(sys.modules, {'native_current_head_policy_verify_v1': SimpleNamespace(verify_call=self.verified)}):
                values = learner.independent_head_values(binding, group['all_agent_cases'][0], proof['cases'][0], set())
            self.assertEqual(len(values), len(group['all_agent_cases'][0]['generated']))
            for field, bad in [('current_policy_identity_verified', False), ('verified_policy', proof['binding']['policy'] if policy['version'] != 'base' else {'version': 'wrong'})]:
                def failed(binding, case, http):
                    return {**self.verified(binding, case, http), field: bad}
                with (patch.dict(sys.modules, {'native_current_head_policy_verify_v1': SimpleNamespace(verify_call=failed)}),
                      self.assertRaisesRegex(ValueError, 'actual policy witness')):
                    learner.independent_head_values(binding, group['all_agent_cases'][0], proof['cases'][0], set())

    def test_full_updated_producer_preserves_original_calls_and_checkpoint(self):
        for record in self.records:
            record.update(policy_version='iteration-1', policy_checkpoint='b' * 64)
        self.path.write_text(json.dumps(self.records))
        group, provenance, binding_path = self.capture_provenance()
        group.update(policy_version='iteration-1', checkpoint_id='b' * 64)
        group_path = self.directory / 'complete_group_binding_v1.json'
        group_path.write_text(json.dumps(group))
        proof = json.loads(provenance.read_text())
        proof['complete_group_binding']['sha256'] = learner.old.file_sha256(group_path)
        provenance.write_text(json.dumps(proof))
        binding = json.loads(binding_path.read_text())
        binding['policy'] = {'version': 'iteration-1', 'alias': 'CPU-updated', 'checkpoint': 'b' * 64}
        binding_path.write_text(json.dumps(binding))
        with patch.dict(sys.modules, {'native_current_head_policy_verify_v1': SimpleNamespace(verify_call=self.verified)}):
            result = producer.prepare(provenance, binding_path)
        artifact = json.loads(Path(result['path']).read_text())
        self.assertEqual(artifact['policy_version'], 'iteration-1')
        self.assertEqual(artifact['policy_checkpoint'], 'b' * 64)
        self.assertEqual(artifact['prepared_rollouts_sha256'], learner.old.file_sha256(self.path))
        self.assertEqual(len(artifact['cases']), group['total_raw_agent_calls'])
        self.assertFalse(result['optimizer_admission'])

    def test_final_namespace_kind_and_consumed_group_gate_remain_bound(self):
        self.assertIs(producer.learner, learner)
        self.assertIs(producer.prepare.__globals__, producer.__dict__)
        for name in ('update', '_update', 'main', 'verify_native_values', 'independent_head_values',
                     'audit_rollout_parity', 'guarded_optimizer_step', 'save_adapter', 'verify_resume', 'restore_resume', '_parent_admission'):
            self.assertIs(getattr(learner, name).__globals__, learner.__dict__, name)
        learner.configure_policy_factory(learner.POLICY_FACTORIES[0])
        self.assertEqual(learner.CONTRACT['kind'], 'resum_grpo_training_native_value_v4')
        self.assertEqual(learner.CONTRACT['steps_per_fresh_complete_group'], 1)
        self.assertFalse(learner.CONTRACT['same_group_reuse'])
        self.assertIn('resum_grpo_training_native_value_admissions_v4', learner._parent_admission.__code__.co_consts)
        self.assertIn('resum_grpo_training_native_value_v4_source_review', learner._parent_admission.__code__.co_consts)

    def test_updated_audit_requires_actual_learner_adapter_checksum(self):
        schedule = [(rollout, segment, 0., True) for rollout in self.rollouts for segment in rollout.segments]
        learner._ACTIVE_ADMISSION['runtime_contract']['policy_version'] = 'iteration-1'
        with (patch.object(learner, '_PREPARATION_NATIVE', {'policy_checkpoint': 'wrong-adapter'}, create=True),
              patch.object(learner.old.resum, 'adapter_state', side_effect=self.state),
              self.assertRaisesRegex(RuntimeError, 'adapter bytes differ')):
            learner.audit_rollout_parity(self.policy, schedule, 'cpu')
        checkpoint = learner.adapter_checksum(self.state(self.policy))
        with (patch.object(learner, '_PREPARATION_NATIVE', {'policy_checkpoint': checkpoint}, create=True),
              patch.object(learner.old.resum, 'adapter_state', side_effect=self.state)):
            self.assertTrue(learner.audit_rollout_parity(self.policy, schedule, 'cpu')['strict_native_current_behavior_parity_passed'])


if __name__ == '__main__':
    unittest.main()
