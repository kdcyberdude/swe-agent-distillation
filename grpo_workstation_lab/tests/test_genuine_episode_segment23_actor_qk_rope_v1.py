import copy
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
import genuine_episode_segment23_actor_qk_rope_v1 as candidate
import natural17_operation_trace_world3_v1 as controls
from qat_actor_aligned_qk_rope_v1 import fused_attention_forward
from qat_actor_aligned_gelu_mlp_v1 import actor_aligned_gelu_forward, select_actor_aligned_gelu
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP


class TwoArmChecks(unittest.TestCase):
    def test_actual_GELU_and_False_hardware_references(self):
        for rank in range(3):
            pair = candidate.read_json(ROOT / f'grpo_workstation_lab/experiments/GENUINEEPISODEWORLD3REPLAY2/rank_{rank}_result.json')
            gelu = candidate.read_json(ROOT / f'grpo_workstation_lab/experiments/GENUINEEPISODEWORLD3REPLAY3/rank_{rank}_result.json')
            self.assertEqual(len(candidate.previous.checked_reference(pair, rank, pair['uuid'])), 935)
            self.assertEqual(candidate.checked_gelu_reference(gelu, rank, gelu['uuid'])[201], -11.187518119812012)
            for mutate in (lambda r: r.update(rank=rank+1),
                           lambda r: r.update(allow_bf16_reduced_precision_reduction=True),
                           lambda r: r['head_audits'][0]['learner_scores'].pop()):
                bad = copy.deepcopy(gelu)
                mutate(bad)
                with self.assertRaises(ValueError):
                    candidate.checked_gelu_reference(bad, rank, gelu['uuid'])
        self.assertFalse(torch.cuda.is_initialized())

    def test_meta_one_policy_two_arm_identity(self):
        policy = candidate.make_policy(controls.previous.prior.controls.BASE)
        identity = {n: id(p) for n,p in policy.named_parameters()}
        self.assertTrue(all(l.self_attn.forward.__func__ is fused_attention_forward for l in policy.text_model.layers))
        self.assertTrue(all(l.mlp._original_forward is Gemma4TextMLP.forward for l in policy.text_model.layers))
        select_actor_aligned_gelu(policy)
        self.assertEqual(identity, {n: id(p) for n,p in policy.named_parameters()})
        self.assertTrue(all(l.self_attn.forward.__func__ is fused_attention_forward for l in policy.text_model.layers))
        self.assertTrue(all(l.mlp._original_forward is actor_aligned_gelu_forward for l in policy.text_model.layers))
        self.assertTrue(all(p.is_meta for p in policy.parameters()))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
