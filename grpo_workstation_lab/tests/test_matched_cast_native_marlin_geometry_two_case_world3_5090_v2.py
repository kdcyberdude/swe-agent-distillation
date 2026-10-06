from pathlib import Path
import sys
import unittest
import torch

LAB=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LAB/'adapters'))
import matched_cast_native_marlin_geometry_two_case_world3_5090_v2 as candidate
import qat_actor_matched_cast_rmsnorm_v1 as weighted
import qat_actor_matched_cast_v_rsqrt_v1 as unweighted

class BindingChecks(unittest.TestCase):
    def test_meta_topology_identity_registry_and_loader(self):
        base=candidate.frozen.frozen.hardware.previous.prior.controls.BASE
        policy=candidate.factory21.previous.make_policy(base)
        keys=tuple(policy.state_dict());parameters={n:id(p) for n,p in policy.named_parameters()}
        modules={n:id(m) for n,m in policy.named_modules()}
        candidate.geometry.select_native_marlin_geometry(policy,base,candidate.factory21.REGISTRY)
        self.assertEqual(keys,tuple(policy.state_dict()))
        self.assertEqual(len(keys),1053)
        self.assertEqual(parameters,{n:id(p) for n,p in policy.named_parameters()})
        self.assertEqual(modules,{n:id(m) for n,m in policy.named_modules()})
        self.assertEqual(sum(getattr(m.forward,'__func__',None) is candidate.geometry._geometry_native_linear_forward for m in policy.modules()),410)
        self.assertEqual(sum(getattr(m.forward,'__func__',None) is candidate.geometry._geometry_chunk_forward for m in policy.modules()),170)
        self.assertEqual(sum(m.forward.__func__ is weighted.chunked_forward and m._grpo_actor_preweight_bf16 for m in policy.text_model.modules() if getattr(m,'with_scale',False)),361)
        self.assertTrue(all(layer.self_attn.v_norm.forward.__func__ is unweighted.chunked_forward and layer.self_attn.v_norm._grpo_actor_v_rsqrt for layer in policy.text_model.layers))
        self.assertEqual(sum(p.requires_grad for p in policy.parameters()),220)
        self.assertIs(policy.lm_head.weight,policy.text_model.embed_tokens.weight)
        self.assertIs(candidate.factory21.init_policy,candidate.factory21.previous.init_policy)
        self.assertEqual(len(policy._native_geometry_registry),262)
        registry=policy._native_geometry_registry
        for ids in ([2],[2,105]):
            row=registry[candidate.geometry.token_fingerprint(ids)]
            self.assertEqual((row['input_tokens'],row['sequence_tokens']),(1,len(ids)))
        with self.assertRaisesRegex(RuntimeError,'Unknown token sequence'):
            policy(torch.tensor([[2,987654321]],dtype=torch.long))
        candidate.geometry.bind_native_marlin_capacity_context(policy)
        self.assertEqual(len(policy._native_geometry_registry),264)
        ids=[i%256+42 for i in range(32768)];ids[0]=2
        for values in (ids,ids[:-1]):
            row=registry[candidate.geometry.token_fingerprint(values)]
            self.assertEqual((row['input_tokens'],row['sequence_tokens']),(16384,len(values)))
        self.assertFalse(torch.cuda.is_initialized())

    def test_same_forward_scorer_and_diagnostic_comparison(self):
        self.assertEqual(candidate.run.__code__.co_code,candidate.frozen.run.__code__.co_code)
        self.assertEqual(tuple('compare_dense_baseline' if n=='compare_native_baseline' else n for n in candidate.run.__code__.co_names),candidate.frozen.run.__code__.co_names)
        self.assertIs(candidate.run.__globals__['make_policy'],candidate.factory21.make_policy)
        self.assertEqual(candidate.ARMS,((candidate.PHASE,True),))
        self.assertIn('geometry_vs_native_factory19_comparison',str(candidate.run.__code__.co_consts))
        self.assertIn('selected_two_head_rows.pt',str(candidate.run.__code__.co_consts))
        read=candidate.read_json;cache=candidate.native.cache_readout;geometry=candidate.geometry.geometry_readout
        candidate.read_json=lambda p:{'phases':{candidate.frozen.PHASE:{'segments':[{'segment_index':0,'learner_scores':[1.]},{'segment_index':13,'learner_scores':[2.]}]}}}
        candidate.native.cache_readout=lambda:{'CPU_prepared_bytes':42}
        candidate.geometry.geometry_readout=lambda:{'generated_M1_calls':3}
        try:
            result=candidate.compare_native_baseline({candidate.PHASE:{'segments':[{'segment_index':0,'learner_scores':[1.]},{'segment_index':13,'learner_scores':[2.1]}]}},{'native_baseline_references':[{'path':'frozen'}]},0)
            self.assertTrue(result['cases'][0]['all_geometry_scores_exact_native_baseline'])
            self.assertFalse(result['cases'][1]['all_geometry_scores_exact_native_baseline'])
            self.assertEqual(result['geometry_backend']['generated_M1_calls'],3)
        finally:
            candidate.read_json=read;candidate.native.cache_readout=cache;candidate.geometry.geometry_readout=geometry

if __name__=='__main__':unittest.main()
