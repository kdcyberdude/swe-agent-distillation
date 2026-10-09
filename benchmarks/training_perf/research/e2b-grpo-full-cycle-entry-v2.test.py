"""Synthetic tiny CPU integration fixtures; no real GRPO/actor/quality evidence."""
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch
from torch import nn

PATH=Path(__file__).with_name('e2b-grpo-full-cycle-entry-v2.py')
spec=importlib.util.spec_from_file_location('e2b_cycle_fixture',PATH)
entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
torch.set_num_threads(2)
NATIVE=entry.native()
CAPTURE=entry.module('grpo_workstation_lab/adapters/live_sampler_density_capture_v1.py','_e2b_density_fixture')


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__();torch.manual_seed(17)
        self.embedding=nn.Embedding(9,3,dtype=torch.bfloat16);self.embedding.requires_grad_(False)
        self.lora_B=nn.Linear(3,3,bias=False,dtype=torch.bfloat16);nn.init.zeros_(self.lora_B.weight)
        self.lm_head=nn.Linear(3,9,bias=False,dtype=torch.bfloat16);self.lm_head.requires_grad_(False)
        self.config=SimpleNamespace(final_logit_softcapping=4.)
    def forward(self,ids):return self.lora_B(self.embedding(ids))


def step(token,logprob,temperature=1.):
    params=SimpleNamespace(temperature=temperature,top_p=1.,top_k=0,min_p=0.,presence_penalty=0.,frequency_penalty=0.,repetition_penalty=1.)
    metadata=SimpleNamespace(temperature=[temperature],top_p=None,top_k=None,presence_penalties=[0.],frequency_penalties=[0.],
        repetition_penalties=[1.],logitsprocs=SimpleNamespace(argmax_invariant=[],non_argmax_invariant=[]),
        thinking_budget_state_holder=None,allowed_token_ids_mask=None,bad_words_token_ids={},spec_token_ids=None,
        all_greedy=False,no_penalties=True)
    return CAPTURE.capture_step(params=params,metadata=metadata,index=0,sampled_id=token,raw_logprob=logprob,logprobs_mode='raw_logprobs')


def group():
    identity={'base_model':entry.MODEL,'precision':'bf16','config_sha256':NATIVE.CONFIG_SHA256,
        'snapshot_sha256':'a'*64,'base_checkpoint_sha256':'b'*64,'policy_version':'cpu_fixture',
        'policy_checkpoint':'c'*64,'actor_epoch':'CPU_FAKE_UNIT_ONLY'}
    records=[]
    for index in range(6):
        ids=[index+1,1,(index+2)%9];old=-math.log(9.)
        segment={'input_ids':ids,'action_mask':[False,False,True],'old_logprobs':[None,None,old],'resum_segment_index':0}
        density={'steps':[step(ids[-1],old)],'finish_reason':'stop','stop_reason':None}
        record={'task_id':'fastapi_14301','rollout_id':f'CPU_FIXTURE_{index}','policy_version':identity['policy_version'],
            'policy_base':entry.MODEL,'policy_precision':'bf16','policy_checkpoint':identity['policy_checkpoint'],
            'base_checkpoint_sha256':identity['base_checkpoint_sha256'],'reward':float(index==0),'reward_source':'grader:CPU_UNIT_FIXTURE_ONLY',
            'segments':[segment],'request_token_counts':[{'input_tokens':2,'output_tokens':1}],'density_calls':[density],
            'environment_reset_id':f'CPU_ENV_{index}','seed':700+index,'snapshot_sha256':identity['snapshot_sha256'],
            'actor_identity':identity,'reset_observed':True,'tool_attempt':True,'cycle_id':'CPU_CYCLE_ONLY','attempt_index':index,
            'direct_source_sha256':{}}
        records.append(record)
    return {'kind':'e2b_native_fresh_K6_group_v2','synthetic':False,'cycle_id':'CPU_CYCLE_ONLY','actor_identity':identity,
        'rollouts':records,'direct_source_sha256':{}}


class EntryTests(unittest.TestCase):
    def test_complete_density_masks_and_frozen_epoch_validation(self):
        document=group();rows=entry.validate_group(document,identity=document['actor_identity'],verify_sources=False)
        self.assertEqual(len(rows),6);self.assertEqual(sum(r.action_count for r in rows),6)
        cases=[]
        a=copy.deepcopy(document);a['rollouts'][1]['environment_reset_id']=a['rollouts'][0]['environment_reset_id'];cases.append(a)
        a=copy.deepcopy(document);a['rollouts'][2]['actor_identity']['actor_epoch']='WRONG';cases.append(a)
        a=copy.deepcopy(document);a['rollouts'][3]['cycle_id']='OLD_CYCLE';cases.append(a)
        a=copy.deepcopy(document);a['rollouts'][4]['segments'][0]['action_mask']=[False,True,True];cases.append(a)
        a=copy.deepcopy(document);a['rollouts'][5]['density_calls'][0]['steps'][0]=step(7,-math.log(9.),2.);cases.append(a)
        a=copy.deepcopy(document);a['rollouts'][0]['density_calls'][0]['finish_reason']='abort';cases.append(a)
        a=copy.deepcopy(document);a['rollouts'][0]['segments'][0]['old_logprobs'][-1]-=.1;cases.append(a)
        for bad in cases:
            with self.assertRaises(ValueError):entry.validate_group(bad,identity=document['actor_identity'],verify_sources=False)
        self.assertNotIn('fastapi_15972',entry.allowed_tasks())
        self.assertFalse(torch.cuda.is_initialized())

    def test_objective_update_reuse_guard_and_adapter_adam_rng_resume(self):
        document=group();rollouts=entry.validate_group(document,identity=document['actor_identity'],verify_sources=False)
        policy=TinyPolicy();optimizer=torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],lr=1e-5)
        result=entry.train_one_group(policy,rollouts,optimizer,prepared_sha256='d'*64)
        self.assertEqual(result['optimizer_steps'],1);self.assertFalse(result['zero_variance_group'])
        self.assertEqual(result['audit']['action_tokens'],6)
        self.assertGreater(result['replicated_DDP_grad_norm_before_clip'],0)
        self.assertTrue(all(p.grad is None for p in policy.parameters() if not p.requires_grad))
        with self.assertRaisesRegex(ValueError,'reused'):entry.train_one_group(policy,rollouts,optimizer,prepared_sha256='d'*64)
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/'rank0.resume.pt';entry.save_resume(policy,optimizer,file,identity=document['actor_identity'],cycle_id=document['cycle_id'],steps=1)
            rng=torch.random.get_rng_state().clone();expected=policy.lora_B.weight.detach().clone()
            restored=TinyPolicy();fresh=torch.optim.AdamW([p for p in restored.parameters() if p.requires_grad],lr=1e-5)
            steps=entry.restore_resume(restored,fresh,file,identity=document['actor_identity'],cycle_id=document['cycle_id'])
            self.assertEqual(steps,1);self.assertTrue(torch.equal(restored.lora_B.weight,expected));self.assertTrue(torch.equal(torch.random.get_rng_state(),rng))
            self.assertEqual(float(next(iter(fresh.state.values()))['step']),1.)
            self.assertEqual(fresh._e2b_consumed_groups,['d'*64])
            with self.assertRaisesRegex(ValueError,'identity'):entry.restore_resume(restored,fresh,file,identity=document['actor_identity'],cycle_id='OTHER')

    def test_zero_variance_has_no_optimizer_or_adam_state(self):
        document=group()
        for record in document['rollouts']:record['reward']=0.
        rows=entry.validate_group(document,identity=document['actor_identity'],verify_sources=False)
        policy=TinyPolicy();before=policy.lora_B.weight.detach().clone();optimizer=torch.optim.AdamW([policy.lora_B.weight],lr=1e-5)
        result=entry.train_one_group(policy,rows,optimizer,prepared_sha256='e'*64)
        self.assertEqual(result['optimizer_steps'],0);self.assertTrue(result['zero_variance_group'])
        self.assertFalse(optimizer.state);self.assertTrue(torch.equal(before,policy.lora_B.weight))

    def test_same_interval_calls_share_original_token_denominator(self):
        document=group()
        for record in document['rollouts']:
            record['segments']*=2;record['request_token_counts']*=2;record['density_calls']*=2
        rows=entry.validate_group(document,identity=document['actor_identity'],verify_sources=False)
        denominators,intervals=NATIVE.objective.compaction_denominators(rows)
        self.assertEqual(intervals,6);self.assertEqual(set(denominators.values()),{2})
        policy=TinyPolicy();advantages=NATIVE.objective.rollout_advantages(rows)
        a=advantages[(rows[0].task_id,rows[0].rollout_id)]
        loss=NATIVE.segment_loss(policy,rows[0].segments[0],a,compaction_action_count=2,compaction_count=6)
        scores=NATIVE.score_selected_actions(policy,rows[0].segments[0])
        expected=NATIVE.objective.clipped_grpo_loss(scores,torch.tensor([-math.log(9.)]),a,clip_epsilon=.2)/12
        self.assertTrue(torch.equal(loss,expected))

    def test_actor_export_actual_topology_byte_mapping_only(self):
        config=json.loads((NATIVE.BASE/'config.json').read_text())['text_config']
        expected=entry.expected_actor_shapes(config)
        self.assertEqual(len(expected),100)
        self.assertEqual(sum('q_proj.lora_A' in k for k in expected),35)
        self.assertEqual(sum('v_proj.lora_A' in k for k in expected),15)
        self.assertFalse(any('.layers.15.' in k and '.v_proj.' in k for k in expected))
        self.assertEqual(expected['base_model.model.model.language_model.layers.4.self_attn.q_proj.lora_B.weight'],[4096,32])
        self.assertEqual(expected['base_model.model.model.language_model.layers.4.self_attn.v_proj.lora_B.weight'],[512,32])
        tensors={k:nn.Parameter(torch.zeros(shape,dtype=torch.bfloat16)) for k,shape in expected.items()}
        first=next(k for k in tensors if k.endswith('lora_B.weight'))
        with torch.no_grad():tensors[first].flatten()[0]=1
        class AdapterFixture:
            def named_parameters(self):return iter((('text_model.'+k.split('model.language_model.')[1],v) for k,v in tensors.items()))
        with tempfile.TemporaryDirectory() as tmp:
            report=entry.export_actor_adapter(AdapterFixture(),Path(tmp)/'export',identity=group()['actor_identity'])
            self.assertEqual(report['projection_count'],50);self.assertEqual(report['nonzero_B_elements'],1)
            self.assertFalse(report['runtime_loaded_adapter_verified'])
            self.assertEqual(report['safetensors_file_sha256'],entry.sha(Path(tmp)/'export/adapter_model.safetensors'))

    def test_full_cycle_six_fresh_attempt_order_and_closed_reload_contract(self):
        document=group();events=[]
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'CPU_UNIT_SOURCE.json';source.write_text('{"unit_fixture":true}')
            link={str(source):entry.sha(source)}
            def collect(index,identity,cycle_id):
                events.append('collect'+str(index));record=copy.deepcopy(document['rollouts'][index]);record['direct_source_sha256']=link;return record
            def learn(rows,capture):events.append('learn');return {'optimizer_steps':1,'adapter_sha256':'f'*64}
            def actor(export):events.append('actor');return {'actual_adapter_bytes_loaded':True,'adapter_projection_count':50,'actual_nonzero_B_bytes_loaded':True,'adapter_sha256':export['adapter_sha256']}
            def learner(export):events.append('learner');return {'adapter_sha256':export['adapter_sha256'],'optimizer_steps':1,'adam_restored':True,'rank_rng_restored':True,'fresh_process':True}
            result=entry.full_cycle(collect_attempt=collect,identity=document['actor_identity'],cycle_id=document['cycle_id'],
                learn_export=learn,actor_reload=actor,fresh_learner_reload=learner)
            self.assertEqual(events,[*(f'collect{i}' for i in range(6)),'learn','actor','learner'])
            self.assertEqual(result['fresh_attempts'],6);self.assertGreater(result['complete_wall_seconds'],0)
            def invalid_actor(export):return {**actor(export),'adapter_sha256':'0'*64}
            with self.assertRaisesRegex(ValueError,'witnesses'):entry.full_cycle(collect_attempt=collect,identity=document['actor_identity'],cycle_id=document['cycle_id'],learn_export=learn,actor_reload=invalid_actor,fresh_learner_reload=learner)


if __name__=='__main__':unittest.main(verbosity=2)
