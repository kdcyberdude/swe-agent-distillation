import copy
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
import genuine_episode_segment23_actor_qk_initial_v1 as candidate
import natural17_operation_trace_world3_v1 as controls
from qat_actor_fused_norm_carry_v1 import carry_decoder_forward, carry_model_forward
from qat_actor_aligned_qk_rope_v1 import fused_attention_forward
from qat_actor_aligned_gelu_mlp_v1 import actor_aligned_gelu_forward, select_actor_aligned_gelu
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP


class InitialArmChecks(unittest.TestCase):
    def test_actual_hardware_bound_QK_two_arm_reference(self):
        for rank in range(3):
            ref = candidate.read_json(ROOT / f'grpo_workstation_lab/experiments/GENUINEEPISODEWORLD3REPLAY6/rank_{rank}_result.json')
            scores = candidate.checked_qk_reference(ref, rank, ref['uuid'])
            self.assertEqual(scores['QK_plus_carry'][201], -11.187517166137695)
            self.assertEqual(scores['GELU_plus_QK_plus_carry'][201], -11.312515258789062)
            for mutate in (lambda r: r.update(rank=rank+1),
                           lambda r: r.update(allow_bf16_reduced_precision_reduction=True),
                           lambda r: r['phases'][0]['head_audits'][0]['learner_scores'].pop()):
                bad = copy.deepcopy(ref)
                mutate(bad)
                with self.assertRaises(ValueError):
                    candidate.checked_qk_reference(bad, rank, ref['uuid'])
        self.assertFalse(torch.cuda.is_initialized())

    def test_meta_one_policy_decoder_QK_then_GELU_identity(self):
        policy = candidate.make_policy(controls.previous.prior.controls.BASE)
        identity = {n: id(p) for n,p in policy.named_parameters()}
        self.assertTrue(all(l.forward.__func__.__code__ is carry_decoder_forward.__code__ for l in policy.text_model.layers))
        self.assertTrue(all(l.self_attn.forward.__func__.__code__ is fused_attention_forward.__code__ for l in policy.text_model.layers))
        self.assertTrue(all(l.mlp._original_forward is Gemma4TextMLP.forward for l in policy.text_model.layers))
        from qat_actor_initial_embedding_variance_v1 import initial_model_forward, initial_input_norm
        self.assertIs(policy.text_model.forward.__func__, initial_model_forward)
        self.assertIs(policy.text_model.layers[0].forward.__func__.__globals__['_actor_input_norm'],initial_input_norm)
        select_actor_aligned_gelu(policy)
        self.assertEqual(identity, {n: id(p) for n,p in policy.named_parameters()})
        self.assertTrue(all(l.forward.__func__.__code__ is carry_decoder_forward.__code__ for l in policy.text_model.layers))
        self.assertTrue(all(l.mlp._original_forward is actor_aligned_gelu_forward for l in policy.text_model.layers))
        self.assertTrue(all(p.is_meta for p in policy.parameters()))
        self.assertFalse(torch.cuda.is_initialized())



if __name__ == '__main__':
    unittest.main()
