"""NEW diagnostic arithmetic identity; original observed-distribution checks retained.

The validator is copied from sealed coreV4 only to preserve source-established
sampler/terminal checks; no previous core or admission identity is modified.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import re

from e2b_chat_capture_v1 import parse_chat

ROOT=Path(__file__).resolve().parents[3]
ARITHMETIC='default_BF16_body_FP32_attention_FP32_head_stable_selected_VJP_v1'
DENSITY='e2b_observed_neutral_distribution_v2'
LEGACY='41269a3e2c4b2e4c4a0c763424337137fbc4ac0dd46ab206f3a96ece7d7430c4'


def required(ok,message):
    if not ok:raise ValueError(message)


def module(relative,name):
    path=ROOT/relative
    required(hashlib.sha256(path.read_bytes()).hexdigest()==LEGACY,'Original terminal helper changed')
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def validate_observed_density(*,witness,prompt_ids,returned_ids,old_logprobs,
                              finish_reason,stop_reason,seed,identity,request_id):
    """Validate actual worker envelope against one natural committed call.

    Source capture/admission remains caller-owned. Loaded legacy processors are
    retained; observed full-vocabulary equality earns the NEW contract only.
    """
    capture=module('grpo_workstation_lab/adapters/live_sampler_density_capture_v1.py','_e2b_terminal_v3')
    required(identity['arithmetic_mode']==ARITHMETIC and identity['sampler_contract']==DENSITY and
        identity['head_dtype']=='float32','Explicit prospective arithmetic/density identity required')
    required(witness['engine_request_id']==request_id and witness['worker_pid']==identity['actor_worker_pid'] and
        witness['CUDA_VISIBLE_DEVICES']==identity['actor_uuid'] and witness['all_passed'], 'Frozen live actor/request binding differs')
    internal=witness['internal_engine_request_id']
    required(re.fullmatch(re.escape(request_id)+r'-[0-9a-f]{8}',internal), 'Original external/internal request binding differs')
    required(type(seed) is int and prompt_ids and returned_ids and len(old_logprobs)==len(returned_ids), 'Explicit original prompt/actions/seed required')
    digest=hashlib.sha256(json.dumps(prompt_ids,separators=(',',':')).encode()).hexdigest()
    expected_alias=identity['actor_alias'] if identity['adapter_sha256'] is not None else None
    for index,step in enumerate(witness['steps']):
        legacy=step['legacy_capture_step'];requested,effective=step['requested'],step['effective_used_fields']
        required(step['density_basis']==DENSITY and step['passed'] and step['full_vocab_logits_byte_equal'] and
            step['requested_and_effective_neutral'] and len(step['raw_FP32_logits_sha256'])==64 and
            step['raw_FP32_logits_sha256']==step['actual_TopKTopP_input_sha256'], 'Actual full-vocabulary distribution equality required')
        required(step['external_engine_request_id']==request_id and step['engine_request_id']==internal and step['action_index']==index and
            step['actual_sampling_seed']==seed and step['prompt_ids_sha256']==digest and
            step['lora_alias']==expected_alias and
            (step['lora_id'] is None if expected_alias is None else step['lora_id']==identity['adapter_id']),
            'Committed action/prompt/seed/adapter binding differs')
        required(step['loaded_processors_observed']==effective['logits_processors'], 'Loaded processors observation was hidden')
        branch=step['actual_penalty_branch']
        required(branch['called'] and branch['no_penalties'] and branch['returned_same_tensor'] and
            len(branch['before_sha256'])==64 and branch['before_sha256']==branch['after_sha256'], 'Actual no-penalty early return required')
        rows=step['raw_penalty_metadata']
        required(set(rows)=={'presence_penalties','frequency_penalties','repetition_penalties'} and all(
            row['dtype']=='torch.float32' and len(row['bits_hex'])==8 and not row['used_by_penalty_branch'] and
            isinstance(row['value_text'],str) for row in rows.values()), 'Original inactive penalty-buffer bits required')
        if step['legacy_capture_available']:
            required(legacy is not None and step['legacy_capture_error'] is None and
                legacy['sampled_token_id']==step['sampled_token_id'] and legacy['raw_model_logprob']==step['raw_model_logprob'], 'Original legacy capture differs')
        else:
            required(legacy is None and isinstance(step['legacy_capture_error'],str) and
                step['legacy_capture_error'].startswith('ValueError: '), 'Original legacy failure must remain explicit')
        required(requested=={'temperature':1.,'top_p':1.,'top_k':0,'min_p':0.,'presence_penalty':0.,'frequency_penalty':0.,'repetition_penalty':1.} and
            effective['temperature']==1 and effective['top_p'] is None and effective['top_k'] is None and
            effective['no_penalties'] and not effective['all_greedy'] and not any(effective[k] for k in (
            'allowed_token_mask','bad_words','thinking_budget','speculative_tokens','structured_outputs','trace_decode',
            'repetition_detection','allowed_token_ids_requested','bad_words_requested','extra_args')), 'Nonneutral observed sampling rejected')
    terminal=capture.finish_call(steps=witness['steps'],returned_ids=returned_ids,finish_reason=finish_reason,
        stop_reason=stop_reason,completion_tokens=len(returned_ids))
    required(terminal['sampling_logprobs']==terminal['raw_model_logprobs']==old_logprobs,
        'Original behavior probability was replaced or differs')
    return terminal


def request_body(case,alias,request_id):
    required(re.fullmatch(r'e2b-[0-9a-f]{32}',request_id),'Bound chat request ID required')
    return {'model':alias,'messages':case['messages'],'tools':case['tools'],
        'chat_template_kwargs':{'enable_thinking':True},'request_id':request_id,
        'max_tokens':512,'temperature':1.,'top_p':1.,'top_k':0,'min_p':0.,
        'presence_penalty':0.,'frequency_penalty':0.,'repetition_penalty':1.,
        'seed':case['seed'],'n':1,'stream':False,'logprobs':True,'top_logprobs':0,
        'return_token_ids':True,'return_tokens_as_token_ids':True,'ignore_eos':False,
        'min_tokens':0,'stop':[],'stop_token_ids':[]}


def captured_segment(body,response,terminal,case):
    required(body['max_tokens']==512 and body['messages']==case['messages'] and
        body['tools']==case['tools'] and body['seed']==case['seed'] and
        body['chat_template_kwargs']=={'enable_thinking':True},'Frozen chat renderer/512 bound required')
    prompt,tokens,scores=parse_chat(body,response,terminal)
    required(prompt==case['input_ids'] and case['prompt_action_mask']==[False]*len(prompt),
        'Frozen rendered prompt/compactor mask changed')
    return {'input_ids':prompt+tokens,'action_mask':[False]*len(prompt)+[True]*len(tokens),
        'old_logprobs':[None]*len(prompt)+scores,'resum_segment_index':case['resum_segment_index']}
