from pathlib import Path
import sys
import unittest

import torch

LAB=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LAB/'adapters'))
import matched_cast_norm_two_case_world3_5090_v4 as candidate
import matched_cast_norm_two_case_world3_v3 as frozen
import qat_actor_matched_cast_rmsnorm_v1 as weighted
import qat_actor_matched_cast_v_rsqrt_v1 as unweighted


class BindingChecks(unittest.TestCase):
    def test_exact_private5090_loader_and_factory18_meta(self):
        self.assertEqual(candidate.ARMS,(('actor93_all421_native_rsqrt',True),))
        self.assertIn((0,1,5),candidate.run.__code__.co_consts)
        self.assertNotIn((2,3,4),candidate.run.__code__.co_consts)
        self.assertEqual(candidate.run.__globals__['ARMS'],candidate.ARMS)
        self.assertIs(candidate.make_policy,candidate.hardware.make_policy)
        self.assertEqual(candidate.hardware.loader.init_policy.__code__,candidate.hardware.original_loader.init_policy.__code__)
        policy=candidate.make_policy(candidate.hardware.previous.prior.controls.BASE)
        self.assertEqual(sum(m.forward.__func__ is weighted.chunked_forward and m._grpo_actor_preweight_bf16
            for m in policy.text_model.modules() if getattr(m,'with_scale',False)),361)
        self.assertTrue(all(m.self_attn.v_norm.forward.__func__ is unweighted.chunked_forward
            and m.self_attn.v_norm._grpo_actor_v_rsqrt for m in policy.text_model.layers))
        self.assertFalse(torch.cuda.is_initialized())

    def test_only_control_flow_mapping_and_head_scoring_preserved(self):
        self.assertIs(candidate.run.__globals__['norm'],frozen.norm)
        self.assertEqual(tuple('natural17_operation_trace_world3_v1' if n=='matched_cast_factory18_episode00_world3_5090_v1' else n
            for n in candidate.run.__code__.co_names if n!='compare_full_episode'),frozen.run.__code__.co_names)
        self.assertIn('matched_cast_factory18_episode00_world3_5090_v1',candidate.run.__code__.co_names)
        self.assertIn('selected_two_head_rows.pt',str(candidate.run.__code__.co_consts))
        # References are comparison data; runtime does not require unknown focused/full equality.
        r={'segments':[{'segment_index':0,'learner_scores':[1.]},{'segment_index':13,'learner_scores':[2.]}]}
        old=candidate.read_json;candidate.read_json=lambda p:r
        try:
            compared=candidate.compare_full_episode({'actor93_all421_native_rsqrt':{'segments':[
                {'segment_index':0,'learner_scores':[1.]},{'segment_index':13,'learner_scores':[2.1]}]}},
                {'full_episode_references':[{'path':'frozen'}]},0)
            self.assertTrue(compared[0]['all_focused_scores_exact_full_episode'])
            self.assertFalse(compared[1]['all_focused_scores_exact_full_episode'])
        finally:candidate.read_json=old


if __name__=='__main__':unittest.main()
