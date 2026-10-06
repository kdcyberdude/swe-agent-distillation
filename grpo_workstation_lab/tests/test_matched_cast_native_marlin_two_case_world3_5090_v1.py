from pathlib import Path
import sys
import unittest

import torch

LAB=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LAB/'adapters'))
import matched_cast_native_marlin_two_case_world3_5090_v1 as candidate
import qat_actor_matched_cast_rmsnorm_v1 as weighted
import qat_actor_matched_cast_v_rsqrt_v1 as unweighted


class BindingChecks(unittest.TestCase):
    def test_meta_factory19_scope_and_unchanged_loader(self):
        base=candidate.frozen.hardware.previous.prior.controls.BASE
        old=candidate.factory19.previous.make_policy(base)
        keys=tuple(old.state_dict());parameters={n:id(p) for n,p in old.named_parameters()}
        modules={n:id(m) for n,m in old.named_modules()}
        candidate.native.select_native_marlin_base(old,base)
        self.assertEqual(keys,tuple(old.state_dict()))
        self.assertEqual(parameters,{n:id(p) for n,p in old.named_parameters()})
        self.assertEqual(modules,{n:id(m) for n,m in old.named_modules()})
        policy=candidate.make_policy(base)
        self.assertEqual(sum(getattr(m.forward,'__func__',None) is candidate.native._native_linear_forward
            for m in policy.text_model.modules()),410)
        groups={m._actor_native_marlin_spec['group_stems']
            for m in policy.text_model.modules() if hasattr(m,'_actor_native_marlin_spec')}
        self.assertEqual(len(groups),240)
        self.assertEqual(sum(len(group)==3 for group in groups),60)
        self.assertEqual(sum(len(group)==2 for group in groups),60)
        self.assertEqual(sum(len(group)==3 and group[1]==group[2] for group in groups),10)
        self.assertEqual(sum(m.forward.__func__ is weighted.chunked_forward and m._grpo_actor_preweight_bf16
            for m in policy.text_model.modules() if getattr(m,'with_scale',False)),361)
        self.assertTrue(all(layer.self_attn.v_norm.forward.__func__ is unweighted.chunked_forward
            and layer.self_attn.v_norm._grpo_actor_v_rsqrt for layer in policy.text_model.layers))
        self.assertEqual(sum(p.requires_grad for p in policy.parameters()),220)
        self.assertIs(policy.lm_head.weight,policy.text_model.embed_tokens.weight)
        self.assertIs(candidate.factory19.init_policy,candidate.factory19.previous.init_policy)
        self.assertEqual(candidate.frozen.hardware.loader.init_policy.__code__,
            candidate.frozen.hardware.original_loader.init_policy.__code__)
        self.assertFalse(torch.cuda.is_initialized())

    def test_frozen_forward_scorer_and_diagnostic_only_comparison(self):
        self.assertEqual(candidate.ARMS,((candidate.PHASE,True),))
        self.assertEqual(candidate.run.__code__.co_code,candidate.frozen.run.__code__.co_code)
        self.assertEqual(tuple('compare_full_episode' if n=='compare_dense_baseline' else n
            for n in candidate.run.__code__.co_names),candidate.frozen.run.__code__.co_names)
        self.assertIs(candidate.run.__globals__['make_policy'],candidate.factory19.make_policy)
        self.assertIs(candidate.run.__globals__['norm'],unweighted)
        self.assertIn((0,1,5),candidate.run.__code__.co_consts)
        self.assertIn('selected_two_head_rows.pt',str(candidate.run.__code__.co_consts))
        previous=candidate.read_json;cache=candidate.native.cache_readout
        candidate.read_json=lambda p:{'phases':{'actor93_all421_native_rsqrt':{'segments':[
            {'segment_index':0,'learner_scores':[1.]},{'segment_index':13,'learner_scores':[2.]}]}}}
        candidate.native.cache_readout=lambda:{'native_forward_calls':2}
        try:
            result=candidate.compare_dense_baseline({candidate.PHASE:{'segments':[
                {'segment_index':0,'learner_scores':[1.]},{'segment_index':13,'learner_scores':[2.1]}]}},
                {'dense_baseline_references':[{'path':'frozen'}]},0)
            self.assertTrue(result['cases'][0]['all_native_scores_exact_dense_baseline'])
            self.assertFalse(result['cases'][1]['all_native_scores_exact_dense_baseline'])
            self.assertEqual(result['native_backend']['native_forward_calls'],2)
        finally:
            candidate.read_json=previous;candidate.native.cache_readout=cache


if __name__=='__main__':unittest.main()
