"""Prospective E2B-only observational sampler + resident-byte worker extension.

The legacy witness remains unchanged/unavailable when processor objects exist.
This new contract observes exact full-vocabulary raw/TopKTopP-input equality,
effective neutral sampling fields and real request-row/token binding. It is not
silently accepted by the legacy full-cycle v2 admission helper.
"""
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import sys

from e2b_actor_resident_witness_v1 import ResidentWitness,require

ROOT=Path(__file__).resolve().parents[3]
LEGACY=ROOT/'grpo_workstation_lab/adapters/live_sampler_density_capture_v1.py'
LEGACY_SHA='41269a3e2c4b2e4c4a0c763424337137fbc4ac0dd46ab206f3a96ece7d7430c4'


def legacy():
    require(hashlib.sha256(LEGACY.read_bytes()).hexdigest()==LEGACY_SHA,'Legacy capture source changed')
    spec=importlib.util.spec_from_file_location('_e2b_original_sampler_capture',LEGACY)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m


def ids_sha(ids):return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()


def tensor_sha(tensor):return hashlib.sha256(tensor.detach().contiguous().cpu().view(__import__('torch').uint8).numpy().tobytes()).hexdigest()


def observe_step(*,params,metadata,raw_logits,topk_input,k,p,sampled_id,raw_logprob,logprobs_mode):
    import torch
    original=legacy().capture_step(params=params,metadata=metadata,index=0,sampled_id=sampled_id,
        raw_logprob=raw_logprob,logprobs_mode=logprobs_mode)
    require(raw_logits.dtype==topk_input.dtype==torch.float32 and raw_logits.shape==topk_input.shape and raw_logits.shape[0]==1,
        'Witness requires same represented FP32 one-request vocabulary rows')
    equal=torch.equal(raw_logits.contiguous().view(torch.uint8),topk_input.contiguous().view(torch.uint8))
    requested=original['requested'];effective=original['effective']
    forbidden=['allowed_token_mask','bad_words','thinking_budget','speculative_tokens','structured_outputs','trace_decode',
        'repetition_detection','allowed_token_ids_requested','bad_words_requested','extra_args']
    neutral=(requested=={'temperature':1.,'top_p':1.,'top_k':0,'min_p':0.,'presence_penalty':0.,'frequency_penalty':0.,'repetition_penalty':1.}
        and effective['temperature']==1 and effective['top_p'] is None and effective['top_k'] is None
        and not effective['all_greedy'] and effective['no_penalties'] and k is None and p is None
        and not any(effective[name] for name in forbidden) and not getattr(params,'min_tokens',0) and not getattr(params,'logit_bias',None))
    selected=torch.log_softmax(raw_logits,dim=-1)[0,sampled_id].item()
    require(abs(selected-raw_logprob)<=1e-6,'Sampler raw selected score differs from original logits')
    passed=bool(equal and neutral)
    return {'sampled_token_id':sampled_id,'raw_model_logprob':raw_logprob,
        'sampling_logprob':raw_logprob if passed else None,'density_basis':'e2b_observed_neutral_distribution_v1' if passed else 'unavailable',
        'legacy_capture_step':original,'loaded_processors_observed':effective['logits_processors'],
        'full_vocab_logits_byte_equal':equal,'requested_and_effective_neutral':bool(neutral),
        'raw_FP32_logits_sha256':tensor_sha(raw_logits),'actual_TopKTopP_input_sha256':tensor_sha(topk_input),
        'vocabulary_size':raw_logits.shape[1],'passed':passed,
        'scope':'Observed same distribution logits for this committed one-request token; loaded processors not hidden or replaced'}


def bind_internal_id(external,actual,previous=None):
    require(isinstance(actual,str) and re.fullmatch(re.escape(external)+r'-[0-9a-f]{8}',actual),
        'Actual internal request does not match installed external-ID randomization')
    require(previous is None or previous==actual,'Armed request rebound to a different internal ID')
    return actual


class DensityWitness(ResidentWitness):
    def e2b_begin_distribution_witness(self,request_id,prompt_sha256,lora_alias,lora_directory,max_steps):
        """Arm at a quiet local RPC boundary; caller sends one new completion."""
        import torch
        require(not hasattr(self,'_e2b_density_arm'),'Previous witness has not been collected')
        require(type(request_id) is str and request_id.startswith('cmpl-') and request_id.endswith('-0'),'Exact live engine request ID required')
        require(len(prompt_sha256)==64 and 0<int(max_steps)<=32,'Bounded prompt digest/step limit required')
        require(not self.vllm_config.use_v2_model_runner, 'This observational witness requires explicit classic model runner')
        runner=self.model_runner;sampler=runner.sampler;topk=sampler.topk_topp_sampler
        require(not self.vllm_config.speculative_config and not runner.use_async_scheduling,'Initial witness requires synchronous non-speculative sampling')
        state={'request_id':request_id,'prompt_sha256':prompt_sha256,'lora_alias':lora_alias,'lora_directory':lora_directory,
            'max_steps':int(max_steps),'steps':[],'sampler_forward':sampler.forward,'topk_forward':topk.forward,'raw':None,'topk':None}
        def topk_forward(logits,generators,k,p):
            require(state['raw'] is not None and state['topk'] is None,'Unbound or repeated TopKTopP invocation')
            state['topk']={'logits':logits.detach().clone(),'k':k,'p':p}
            return state['topk_forward'](logits,generators,k,p)
        def sampler_forward(logits,sampling_metadata,predict_bonus_token=False,logprobs_mode_override=None):
            require(logits.is_cuda and logits.device==self.device,'Actual resident CUDA logits required')
            rows=list(runner.input_batch.req_ids)
            require(len(rows)==1 and logits.shape[0]==1 and not predict_bonus_token,'Actual request-row mapping differs')
            state['internal_request_id']=bind_internal_id(state['request_id'],rows[0],state.get('internal_request_id'))
            req=runner.requests[state['internal_request_id']]
            require(ids_sha(req.prompt_token_ids)==state['prompt_sha256'],'Actual resident prompt IDs differ')
            actual=req.lora_request
            if state['lora_alias']:
                require(actual is not None and actual.lora_name==state['lora_alias'] and Path(actual.lora_path).resolve()==Path(state['lora_directory']).resolve(),'Actual request-selected adapter binding differs')
            else:require(actual is None,'Base request selected an adapter')
            require(len(state['steps'])<state['max_steps'],'Extra sampled token beyond admitted completion limit')
            state['raw']=logits.detach().float().clone();state['topk']=None
            output=state['sampler_forward'](logits,sampling_metadata,predict_bonus_token,logprobs_mode_override)
            require(state['topk'] is not None and tuple(output.sampled_token_ids.shape)==(1,1),'Missing actual sampling stage/token')
            token=int(output.sampled_token_ids[0,0]);scores=output.logprobs_tensors
            require(scores is not None and int(scores.logprob_token_ids[0,0])==token,'Raw selected score/token output alignment differs')
            step=observe_step(params=req.sampling_params,metadata=sampling_metadata,raw_logits=state['raw'],
                topk_input=state['topk']['logits'],k=state['topk']['k'],p=state['topk']['p'],sampled_id=token,
                raw_logprob=float(scores.logprobs[0,0]),logprobs_mode=logprobs_mode_override or sampler.logprobs_mode)
            step.update(engine_request_id=req.req_id,external_engine_request_id=state['request_id'],actual_sampling_seed=req.sampling_params.seed,
                lora_alias=actual.lora_name if actual else None,lora_id=actual.lora_int_id if actual else None,
                prompt_ids_sha256=state['prompt_sha256'],action_index=len(state['steps']))
            state['steps'].append(step);state['raw']=None;state['topk']=None
            require(step['passed'],'Actual sampler distribution witness rejected')
            return output
        sampler.forward=sampler_forward;topk.forward=topk_forward;self._e2b_density_arm=state
        return {'armed':True,'engine_request_id':request_id,'worker_pid':os.getpid(),'max_steps':int(max_steps)}

    def e2b_take_distribution_witness(self,request_id):
        """Caller invokes after natural terminal HTTP response, before next call."""
        require(hasattr(self,'_e2b_density_arm'),'No witness armed');state=self._e2b_density_arm
        require(state['request_id']==request_id,'Witness request identity differs')
        runner=self.model_runner;runner.sampler.forward=state['sampler_forward'];runner.sampler.topk_topp_sampler.forward=state['topk_forward']
        del self._e2b_density_arm
        return {'kind':'e2b_actual_distribution_witness_v1','engine_request_id':request_id,'internal_engine_request_id':state.get('internal_request_id'),'steps':state['steps'],
            'all_passed':bool(state['steps']) and all(s['passed'] for s in state['steps']),'worker_pid':os.getpid(),
            'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'legacy_helper_changed':False,
            'scope':'Prospective one-request E2B actual sampler logits/config/token binding. Caller must independently finish_call with natural returned terminal IDs; not legacy v2 admission.'}
