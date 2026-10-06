"""Complete-call selection, original objective expectation and durable audit checks."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'grpo_workstation_lab/adapters'))
import qatrecomputed_engineering_minibatch_update_v28 as u
import qatrecomputed_engineering_update_v27 as previous
import k6_minibatch_engineering_restore_only_v28 as restore
import torch

SELECTION=json.loads(u.SELECTION_RECORD.read_text())
ARGS=SimpleNamespace(base_sha256='1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20',policy_version='base',next_policy_version='engineering28-minibatch-p1',learning_rate=1e-5,maximum_segment_tokens=32768,backward_only=False,rollouts=Path(SELECTION['full_prepared_path']),provenance=Path(SELECTION['full_provenance_path']),resume=None)


class Minibatch(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.rollouts=u.validate_rollouts(ARGS.rollouts,'base',ARGS.base_sha256,32768)
  cls.advantages=u.old.resum.rollout_advantages(cls.rollouts)

 def test_fixed_uniform_complete_objects_and_original_denominators(self):
  selected=u.selected_complete_calls(self.rollouts)
  self.assertEqual([row[2] for row in selected],[16,6,16,11,13,6])
  self.assertEqual([len(row[0].segments) for row in selected],[24,22,24,24,22,14])
  self.assertEqual([row[0].action_count for row in selected],[11606,3929,9001,9171,3563,7484])
  self.assertEqual(sum(row[1].action_count for row in selected),1867)
  for rank,(rollout,segment,index) in enumerate(selected):
   item,=u.serialized_segment_schedule(self.rollouts,self.advantages,rank=rank,world_size=6)
   self.assertIs(item[0],self.rollouts[rank]);self.assertIs(item[1],self.rollouts[rank].segments[index])
   self.assertEqual(item[2],self.advantages[(rollout.task_id,rollout.rollout_id)]*len(rollout.segments));self.assertTrue(item[3])
  with self.assertRaises(ValueError):u.serialized_segment_schedule(self.rollouts,self.advantages,rank=0,world_size=3)
  with self.assertRaises(ValueError):u.selected_complete_calls(self.rollouts[:-1])
  self.assertFalse(torch.cuda.is_initialized())

 def test_uniform_expectation_matches_full_original_loss_and_preclip_gradient(self):
  theta=torch.tensor([.03,-.04,.06,-.07,.08,-.09],dtype=torch.float64,requires_grad=True)
  full=[];expectation=[]
  for rank,rollout in enumerate(self.rollouts):
   original=[];weighted=[];adv=self.advantages[(rollout.task_id,rollout.rollout_id)];n=len(rollout.segments)
   for index,segment in enumerate(rollout.segments):
    behavior=torch.tensor([p for p,a in zip(segment.old_logprobs,segment.action_mask) if a],dtype=torch.float32)
    # Uneven complete action counts and both active/inactive clipping branches.
    coefficients=torch.linspace(.1,1.1,len(behavior),dtype=torch.float64)
    current=behavior.double()+theta[rank]*coefficients+(index%5-2)*.13
    denominator=rollout.action_count*6
    original.append(u.old.resum.clipped_grpo_loss(current,behavior,adv,clip_epsilon=.2)/denominator)
    weighted.append(u.old.resum.clipped_grpo_loss(current,behavior,adv*n,clip_epsilon=.2)/denominator)
   full.append(torch.stack(original).sum());expectation.append(torch.stack(weighted).mean())
  full_loss=torch.stack(full).sum();expected_loss=torch.stack(expectation).sum()
  torch.testing.assert_close(full_loss,expected_loss,rtol=2e-6,atol=2e-7)
  full_grad,=torch.autograd.grad(full_loss,theta,retain_graph=True);expected_grad,=torch.autograd.grad(expected_loss,theta)
  torch.testing.assert_close(full_grad,expected_grad,rtol=2e-6,atol=2e-7)
  self.assertGreater(float(full_grad.abs().sum()),0)
  # This checks the estimator before global clipping/AdamW; neither nonlinear step is equated.
  self.assertEqual(u.CONTRACT['gradient_estimator_scope'],'unbiased_pre_global_clip_only_not_AdamW_step')

 def test_durable_raw_selected_scope_and_weight_denominator_tamper_rejection(self):
  selected=u.selected_complete_calls(self.rollouts);source={'CPU_fixture_only':'a'*64};runtime=u.runtime_contract(ARGS)
  with tempfile.TemporaryDirectory(prefix='grpo-minibatch28-audit-CPU-') as tmp:
   links={};actuals=[];olds=[];advs=[];ratios=[];raws=[]
   for rank,(rollout,segment,index) in enumerate(selected):
    positions=[i for i,a in enumerate(segment.action_mask) if a]
    old=torch.tensor([segment.old_logprobs[i] for i in positions],dtype=torch.float32);actual=old+.01
    advantage=self.advantages[(rollout.task_id,rollout.rollout_id)];weighted=advantage*len(rollout.segments)
    ratio=(actual-old).clamp(-20,20).exp()
    raw={'rollout_id':rollout.rollout_id,'segment_index':index,'positions':positions,'current_logprobs':actual.tolist(),'behavior_logprobs':old.tolist(),'clamped_ratios':ratio.tolist(),'advantage':weighted,'original_advantage':advantage,'inverse_sampling_weight':len(rollout.segments),'sampling_probability':1/len(rollout.segments),'original_rollout_action_count':rollout.action_count,'original_rollout_segment_count':len(rollout.segments),'reward':rollout.reward}
    receipt={'kind':'genuine_K6_minibatch_engineering_initial_action_audit_rank_v28','rank':rank,'source_sha256':source,'runtime_contract':runtime,'canonical_matched_policy_qualified':False,'raw_segments':[raw]}
    path=Path(tmp)/f'audit-rank{rank}.json';path.write_text(json.dumps(receipt));links[str(rank)]={'path':str(path),'sha256':restore.controls.digest(path)}
    raws.append((path,receipt));actuals.append(actual);olds.append(old);advs.append(torch.full_like(actual,weighted));ratios.append(ratio)
   drift,counts,extrema=u.ratio_statistics(torch.cat(actuals),torch.cat(olds),torch.cat(advs),torch.cat(ratios))
   names=('log_ratio_below_minus20','log_ratio_above20','ratio_below_point8','ratio_above1point2','positive_advantage_actions','negative_advantage_actions','positive_below_point8','positive_above1point2','negative_below_point8','negative_above1point2','active_PPO_clipped_actions')
   metrics={name:int(value) for name,value in zip(names,counts.tolist())};metrics.update({name+'_fraction':value/1867 for name,value in list(metrics.items())})
   parity={'kind':'genuine_K6_minibatch_engineering_initial_action_audit_v28','actions':1867,'segments':6,'original_prepared_actions':44754,'original_prepared_segments':130,'sampling_record_sha256':u.SELECTION_SHA,'prior_full130_audit_borrowed_as_pass':False,'mean_limit':.02,'max_limit':.1,'mean_abs_error':float(drift.abs().double().mean()),'max_abs_error':float(drift.abs().max()),'strict_mean_passed':True,'strict_max_passed':True,'strict_actor_learner_parity_passed':True,'finite_scores':True,'canonical_matched_policy_qualified':False,'audit_receipts':links,'ratio_statistics':metrics,'mean_signed_log_ratio':float(drift.double().mean()),'minimum_signed_log_ratio':float(extrema[0]),'maximum_signed_log_ratio':float(extrema[1]),'minimum_clamped_ratio':float(extrema[2]),'maximum_clamped_ratio':float(extrema[3])}
   report={'optimizer_steps':1,'adapter_sha256':'b'*64,'source_sha256':source,'contract':u.CONTRACT,'rank':0,'parity':parity}
   metadata={'adapter_sha256':'b'*64,'runtime_contract':runtime}
   with patch.object(restore.controls,'pinned',side_effect=lambda path,pins:Path(path)):
    restore.require_engineering_report(report,metadata,source,{},self.rollouts,parity)
    path,receipt=raws[0];receipt['raw_segments'][0]['original_rollout_action_count']=520;path.write_text(json.dumps(receipt));links['0']['sha256']=restore.controls.digest(path)
    with self.assertRaises(ValueError):restore.require_engineering_report(report,metadata,source,{},self.rollouts,parity)
   self.assertFalse(torch.cuda.is_initialized())

 def test_original_math_and_serializer_preserved_typed_scope_honest(self):
  self.assertIs(u.factory,previous.factory);self.assertIs(u.json,previous.json)
  for name in ('_bound_update','update','ratio_statistics'):
   self.assertEqual(getattr(u,name).__code__.co_code,getattr(previous,name).__code__.co_code)
   self.assertEqual(getattr(u,name).__code__.co_consts,getattr(previous,name).__code__.co_consts)
  self.assertEqual(u._observational_backward_segment.__code__.co_code,previous._observational_backward_segment.__code__.co_code)
  self.assertIs(u._bound_update.__globals__,u.__dict__)
  self.assertIs(restore.run.__globals__,restore.__dict__)
  self.assertEqual(u.CONTRACT['kind'],'genuine_K6_minibatch_engineering_update_v28')
  self.assertEqual(u.runtime_contract(ARGS)['selected_segment_indices'],[16,6,16,11,13,6])
  self.assertFalse(u.CONTRACT['canonical_matched_policy_qualified'])
  self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main()
