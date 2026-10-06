"""Version-routing checks; unchanged density/optimizer tests are source-bound reuse."""
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import resum_grpo_training_native_value_v3 as learner
import prepare_native_current_head_values_v2 as producer
import test_resum_grpo_training_native_value_v2 as prior


class ActivationVerifierRouting(unittest.TestCase):
    setUp = FunctionType(prior.IndependentHeadTraining.setUp.__code__,
        {**prior.IndependentHeadTraining.setUp.__globals__, 'learner': learner})
    tearDown = FunctionType(prior.IndependentHeadTraining.tearDown.__code__,
        {**prior.IndependentHeadTraining.tearDown.__globals__, 'learner': learner})
    proof = FunctionType(prior.IndependentHeadTraining.proof.__code__,
        {**prior.IndependentHeadTraining.proof.__globals__, 'learner': learner})
    verified = prior.IndependentHeadTraining.verified

    def test_actual_full_parser_routes_only_new_verifier(self):
        group, proof, path = self.proof()
        with (patch.dict(sys.modules, {
            'native_current_head_verify_v1': SimpleNamespace(verify_call=lambda *args: self.fail('old verifier')),
            'native_current_head_verify_v2': SimpleNamespace(verify_call=self.verified)}),
              patch.object(learner, 'independent_head_values', wraps=learner.independent_head_values) as head):
            learner.verify_native_values(path)
        self.assertEqual(head.call_count, group['total_raw_agent_calls'])
        self.assertEqual(len(learner._NATIVE_VALUES), group['total_raw_agent_calls'])

    def test_successor_namespace_and_producer_reference_are_exact(self):
        self.assertIs(producer.learner, learner)
        self.assertIs(producer.prepare.__globals__, producer.__dict__)
        for name in ('update', '_update', 'main', 'verify_native_values', 'independent_head_values',
                     'audit_rollout_parity', 'guarded_optimizer_step', 'save_adapter', 'verify_resume', '_parent_admission'):
            self.assertIs(getattr(learner, name).__globals__, learner.__dict__, name)
        learner.configure_policy_factory(learner.POLICY_FACTORIES[0])
        self.assertEqual(learner.CONTRACT['kind'], 'resum_grpo_training_native_value_v3')
        self.assertEqual(learner.CONTRACT['steps_per_fresh_complete_group'], 1)
        self.assertIn('resum_grpo_training_native_value_admissions_v3', learner._parent_admission.__code__.co_consts)
        self.assertIn('resum_grpo_training_native_value_v3_source_review', learner._parent_admission.__code__.co_consts)


if __name__ == '__main__':
    unittest.main()
