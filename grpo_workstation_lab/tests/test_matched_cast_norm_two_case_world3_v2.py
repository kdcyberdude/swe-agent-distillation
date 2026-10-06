from pathlib import Path
import sys
import unittest

import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

LAB=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LAB/'adapters'))
import matched_cast_norm_two_case_world3_v2 as candidate


class ManagedViews(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.text_model=torch.nn.ModuleList([candidate.frozen.norm.RecomputedRMSNorm(Gemma4RMSNorm(3).to(dtype=torch.bfloat16)) for _ in range(361)])
        self.state_calls=0

    def state_dict(self,*args,**kwargs):
        self.state_calls+=1
        # Mimic a framework state hook materializing fresh parameter objects.
        for module in self.text_model:module.weight=torch.nn.Parameter(module.weight.detach().clone())
        return super().state_dict(*args,**kwargs)


class PhaseChecks(unittest.TestCase):
    def test_managed_state_views_reproduce_V1_guard_and_V2_no_hook_switch(self):
        policy=ManagedViews()
        with self.assertRaisesRegex(ValueError,'parameter/state identities'):
            candidate.frozen.norm.select_actor_matched_cast_rmsnorm(policy)
        calls=policy.state_calls;identities={name:id(value) for name,value in policy.named_parameters()}
        self.assertIs(candidate.phase_switch(policy,False),policy)
        self.assertIs(candidate.phase_switch(policy,True),policy)
        self.assertEqual(policy.state_calls,calls)
        self.assertEqual(identities,{name:id(value) for name,value in policy.named_parameters()})
        self.assertTrue(all(m._grpo_actor_preweight_bf16 for m in policy.text_model))
        self.assertFalse(torch.cuda.is_initialized())

    def test_same_run_bytecode_and_meta_installer_only(self):
        self.assertIs(candidate.run.__code__,candidate.frozen.run.__code__)
        self.assertIs(candidate.preflight.__code__,candidate.frozen.preflight.__code__)
        self.assertIs(candidate.make_policy,candidate.frozen.make_policy)
        self.assertIs(candidate.norm.select_actor_matched_cast_rmsnorm,candidate.phase_switch)


if __name__=='__main__':unittest.main()
