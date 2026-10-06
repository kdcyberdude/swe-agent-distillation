from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/'adapters'))
import qatrecomputed_engineering_update_v27 as baseline
import qatrecomputed_engineering_performance_v1 as candidate
import qat_bf16_performance_policy_v1 as factory
import qat_length_bucket_schedule_v1 as schedule


class PerformanceBindings(unittest.TestCase):
    def test_loop_loss_and_audit_binding_preserved_with_fresh_admission(self):
        for name in ('_update','audit_rollout_parity','backward_segment'):
            self.assertIs(getattr(candidate,name).__code__,getattr(baseline,name).__code__)
            self.assertIs(getattr(candidate,name).__globals__,candidate.__dict__)
        self.assertIs(candidate.factory,factory)
        self.assertIs(candidate.serialized_segment_schedule,schedule.parallel_segment_schedule)
        self.assertNotEqual(candidate.ADMISSIONS,baseline.ADMISSIONS)
        self.assertNotEqual(candidate.SOURCE_RECORD,baseline.SOURCE_RECORD)
        self.assertFalse(candidate.CONTRACT['canonical_matched_policy_qualified'])
        self.assertIn('qat_bf16_performance_policy_v1',candidate.require_execution_admission.__code__.co_consts)
        self.assertNotIn('qat_bf16_recomputed_policy_v25',candidate.require_execution_admission.__code__.co_consts)
        with patch.dict(candidate.os.environ,{},clear=True),self.assertRaisesRegex(ValueError,'six-GPU lease'):
            candidate.require_execution_admission(None)
        self.assertFalse(torch.cuda.is_initialized())

    def test_factory_keeps_checkpoint_lora_and_tied_meta_parameters(self):
        policy = factory.make_policy(candidate.BASE)
        expected = factory.previous.make_policy(candidate.BASE)
        self.assertEqual(list(policy.state_dict()),list(expected.state_dict()))
        self.assertEqual(policy.config._attn_implementation,'gemma_kv_accumulator_attention_v1')
        self.assertIs(factory.init_policy,factory.previous.init_policy)
        self.assertIs(factory.bf16_lora_forward,factory.previous.bf16_lora_forward)
        self.assertIs(policy.lm_head.weight,policy.text_model.embed_tokens.weight)
        self.assertTrue(all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters()))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
