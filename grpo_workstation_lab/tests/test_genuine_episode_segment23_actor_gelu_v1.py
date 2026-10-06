import copy
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
import genuine_episode_segment23_actor_gelu_v1 as candidate
import natural17_operation_trace_world3_v1 as controls
from qat_actor_aligned_gelu_mlp_v1 import actor_aligned_gelu_forward


class GELUOnlyReplayChecks(unittest.TestCase):
    def test_actual_precisionFalse_reference_and_faults(self):
        for rank in range(3):
            reference = candidate.read_json(ROOT /
                f'grpo_workstation_lab/experiments/GENUINEEPISODEWORLD3REPLAY2/rank_{rank}_result.json')
            scores = candidate.checked_reference(reference, rank, reference['uuid'])
            self.assertEqual(len(scores), 935)
            self.assertEqual(scores[201], -10.81252384185791)
            for mutate in (lambda r: r.update(original_replay_reference_exact=False),
                           lambda r: r.update(rank=rank + 1),
                           lambda r: r['phases'][1].update(allow_bf16_reduced_precision_reduction=True),
                           lambda r: r['phases'][1]['learner_scores'].pop()):
                invalid = copy.deepcopy(reference)
                mutate(invalid)
                with self.assertRaises(ValueError):
                    candidate.checked_reference(invalid, rank, reference['uuid'])
        self.assertFalse(torch.cuda.is_initialized())

    def test_real_meta_world3_loader_only_GELU_overlay(self):
        before = controls.loader.make_policy(controls.previous.prior.controls.BASE)
        after = candidate.make_policy(controls.previous.prior.controls.BASE)
        self.assertEqual(list(before.state_dict()), list(after.state_dict()))
        self.assertEqual(before.config._attn_implementation, after.config._attn_implementation)
        self.assertEqual([n for n, p in before.named_parameters() if p.requires_grad],
                         [n for n, p in after.named_parameters() if p.requires_grad])
        self.assertTrue(all(p.is_meta and p.dtype == torch.bfloat16 for p in after.parameters()))
        self.assertTrue(all(layer.mlp._original_forward is actor_aligned_gelu_forward
                            for layer in after.text_model.layers))
        self.assertTrue(all(type(a) is type(b)
                            and type(a.q_norm) is type(b.q_norm)
                            for a, b in zip((l.self_attn for l in before.text_model.layers),
                                            (l.self_attn for l in after.text_model.layers))))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
