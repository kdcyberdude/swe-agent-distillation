"""Focused conditional carry14/15 factory, learner and zero-step binding guards."""

import copy
import inspect
from pathlib import Path
import sys
from types import FunctionType
import unittest
from unittest.mock import patch
import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP

LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/'adapters'))
import qat_recomputed_serial_update_v11 as prior
import k6_restore_only_v11 as prior_restore
import qat_recomputed_serial_update_v14 as update14
import qat_recomputed_serial_update_v15 as update15
import k6_restore_only_v14 as restore14
import k6_restore_only_v15 as restore15
from qat_actor_fused_norm_carry_v1 import carry_decoder_forward,carry_model_forward,input_norm_with_carry
from qat_actor_aligned_qk_rope_v1 import fused_attention_forward
from qat_actor_aligned_gelu_mlp_v1 import actor_aligned_gelu_forward
ARMS=((14,update14,restore14),(15,update15,restore15))


class CarryBindingTests(unittest.TestCase):
    def test_both_actual60_meta_factories_scope_GELU_carry_closure_and_loader(self):
        for version,update,_ in ARMS:
            policy=update.factory.make_policy(update.BASE)
            self.assertIs(policy.text_model.forward.__func__,carry_model_forward)
            self.assertIs(update.factory.init_policy,prior.factory.init_policy)
            for layer in policy.text_model.layers:
                self.assertIs(layer.forward.__func__.__code__,carry_decoder_forward.__code__)
                self.assertIs(layer.forward.__func__.__globals__['_actor_input_norm'],input_norm_with_carry)
                self.assertIs(layer.self_attn.forward.__func__,fused_attention_forward)
                self.assertIs(layer.mlp._original_forward,Gemma4TextMLP.forward if version==14 else actor_aligned_gelu_forward)
                finish=inspect.getclosurevars(layer.forward.__func__.__globals__['_actor_finish']).nonlocals
                self.assertEqual(finish['layer_index'],layer.layer_idx)
                self.assertIs(finish['final_norm'],policy.text_model.norm if layer.layer_idx==59 else None)
            self.assertFalse(update.CONTRACT['initial_embedding_variance'])
            self.assertEqual(sum(p.requires_grad for p in policy.parameters()),220)
            self.assertEqual(len(policy.state_dict()),1053)
            self.assertIs(policy.lm_head.weight,policy.text_model.embed_tokens.weight)
            self.assertTrue(all(p.is_meta and p.dtype==torch.bfloat16 for p in policy.parameters()))
            del policy

    def test_all_update11_code_and_new_globals_schedule_gate_are_exact(self):
        for version,update,_ in ARMS:
            for name,function in prior.__dict__.items():
                if name in ('bound','value') or not isinstance(function,FunctionType):continue
                if function.__globals__ is prior.__dict__:
                    self.assertIs(getattr(update,name).__code__,function.__code__,name)
                    self.assertIs(getattr(update,name).__globals__,update.__dict__,name)
            self.assertIs(update.serialized_segment_schedule,update.parallel_segment_schedule)
            self.assertIs(update._update.__globals__['factory'],update.factory)
            self.assertEqual(update.CONTRACT['schedule'],prior.CONTRACT['schedule'])
            self.assertFalse(update.CONTRACT['bf16_reduced_precision_reduction'])
            for threshold in (128,.02,.1):self.assertIn(threshold,update.audit_rollout_parity.__code__.co_consts)
            self.assertEqual(update.SOURCE_RECORD.name,f'qat_recomputed_serial_update_v{version}_CPU_candidate.json')

    def test_restore11_static_imports_and_checkpoint_cross_arm_guards(self):
        source,consumed={'scope':'a'*64},'b'*64
        for version,update,restore in ARMS:
            for name,function in prior_restore.__dict__.items():
                if name in ('bound','value') or not isinstance(function,FunctionType):continue
                if function.__globals__ is prior_restore.__dict__:
                    bound=getattr(restore,name)
                    self.assertEqual(bound.__code__.co_code,function.__code__.co_code,name)
                    self.assertEqual(bound.__code__.co_consts,function.__code__.co_consts,name)
                    self.assertEqual(bound.__code__.co_names,tuple(f'qat_recomputed_serial_update_v{version}'
                        if n=='qat_recomputed_serial_update_v11' else n for n in function.__code__.co_names),name)
                    self.assertIs(bound.__globals__,restore.__dict__)
            for function in (restore.preflight,restore._bound_run):
                self.assertIn(f'qat_recomputed_serial_update_v{version}',function.__code__.co_names)
            self.assertEqual(restore.SOURCE_RECORD,update.SOURCE_RECORD)
            metadata={'contract':update.CONTRACT,'source_sha256':source,'base_sha256':restore.controls.CHECKPOINT_SHA,
                'updates_completed':1,'applied_prepared_sha256':[consumed],'source_policy_version':'base',
                'policy_version':'resum-k6-p1','adapter_sha256':'c'*64,
                'status':'update_export_reload_complete_gpu_resume_evaluation_still_required',
                'rank_state_sha256':{str(r):{'optimizer':'d'*64,'rng':'e'*64}for r in range(6)}}
            restore.checkpoint_identity(metadata,source,update.CONTRACT,consumed)
            for wrong in (prior.CONTRACT,update15.CONTRACT if version==14 else update14.CONTRACT):
                changed=copy.deepcopy(metadata);changed['contract']=wrong
                with self.assertRaises(ValueError):restore.checkpoint_identity(changed,source,update.CONTRACT,consumed)

    def test_precision_scope_false_and_fault_finally_restores_both_initial_values(self):
        previous=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        def fault(*args,**kwargs):
            self.assertFalse(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
            raise RuntimeError('carry binding fault')
        try:
            for initial in (False,True):
                for _,update,restore in ARMS:
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=initial
                    for module,target,call in ((update,'_bound_update',update.update),(restore,'_bound_run',restore.run)):
                        with patch.object(module,target,fault),self.assertRaisesRegex(RuntimeError,'carry binding fault'):call(None)
                        self.assertEqual(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,initial)
        finally:torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=previous
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main(verbosity=2)
