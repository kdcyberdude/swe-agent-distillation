import ast
import io
from pathlib import Path
import sys
import unittest

import torch

LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/'adapters'))
import matched_cast_norm_two_case_world3_v1 as previous
import matched_cast_norm_two_case_world3_v3 as candidate
import qat_actor_matched_cast_rmsnorm_v1 as weighted
import natural17_operation_trace_world3_v1 as controls


class IntegrationChecks(unittest.TestCase):
    def test_meta_one_time_hooks_and_boolean_phases(self):
        policy=candidate.make_policy(controls.previous.prior.controls.BASE)
        self.assertEqual(candidate.ARMS,(('actor93_weighted361_only',False),('actor93_all421_native_rsqrt',True)))
        weighted_norms=[m for m in policy.text_model.modules() if getattr(m,'with_scale',False)]
        self.assertEqual(len(weighted_norms),361)
        self.assertTrue(all(m.forward.__func__ is weighted.chunked_forward and m._grpo_actor_preweight_bf16 for m in weighted_norms))
        self.assertTrue(all(layer.self_attn.v_norm._grpo_actor_v_rsqrt is False for layer in policy.text_model.layers))
        parameters={n:id(p) for n,p in policy.named_parameters()}
        policy.state_dict=lambda *a,**k:(_ for _ in ()).throw(AssertionError('No state_dict after installation'))
        for phase,flag in candidate.ARMS:
            candidate.norm.set_actor_v_rsqrt_phase(policy,flag)
            self.assertEqual(parameters,{n:id(p) for n,p in policy.named_parameters()})
        self.assertFalse(torch.cuda.is_initialized())

    def test_scoring_AST_unchanged_and_two_rows_compact(self):
        def scoring_call(module):
            tree=ast.parse(Path(module.__file__).read_text())
            return [ast.dump(n,include_attributes=False) for n in ast.walk(tree) if isinstance(n,ast.Call)
                and isinstance(n.func,ast.Attribute) and n.func.attr=='selected_logprobs']
        self.assertEqual(scoring_call(previous),scoring_call(candidate))
        stream=io.BytesIO();torch.save({'head_rows':torch.zeros(2,5376,dtype=torch.bfloat16),
            'rows':[{'segment_index':0,'action_index':44},{'segment_index':13,'action_index':7}]},stream)
        self.assertLess(len(stream.getvalue()),25*1024)
        stream.seek(0);loaded=torch.load(stream,weights_only=True);self.assertEqual(tuple(loaded['head_rows'].shape),(2,5376))


if __name__=='__main__':unittest.main()
