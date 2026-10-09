"""Only novel chat512, compacted mask and prospective identity bindings."""
import copy
import json
from pathlib import Path
import unittest

from e2b_chat_fp32_attention_v1_protocol import (ARITHMETIC,DENSITY,request_body,
    captured_segment,validate_observed_density)

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]


class ChatBindings(unittest.TestCase):
    def rows(self,index=0):
        case=json.loads((HERE/'e2b_actor_density_v1_inputs.json').read_text())['cases'][index]
        alias='gemma-4-E2B-it' if not index else 'e2b-density-sft-nonzero-v1'
        body=request_body(case,alias,'e2b-'+'a'*32);external='chatcmpl-'+body['request_id']
        choice={'token_ids':[10,11],'logprobs':{'content':[{'token':'token_id:10','logprob':-.2},{'token':'token_id:11','logprob':-.3}]},
            'finish_reason':'tool_calls','stop_reason':None,'message':{'tool_calls':[{'function':{'name':'bash','arguments':'{}'}}]}}
        response={'id':external,'model':alias,'prompt_token_ids':case['input_ids'],'choices':[choice],
            'usage':{'prompt_tokens':len(case['input_ids']),'completion_tokens':2,'total_tokens':len(case['input_ids'])+2}}
        terminal={'kind':'e2b_actual_engine_terminal_v1','finished':True,'model':alias,'request_id':external,
            'engine_request_id':external,'choice_index':0,'prompt_token_ids':case['input_ids'],'token_ids':[10,11],
            'finish_reason':'stop','stop_reason':None}
        return case,body,response,terminal

    def test_two_context_masks_and_actual_short_terminal(self):
        for index in (0,1):
            case,body,response,terminal=self.rows(index);segment=captured_segment(body,response,terminal,case)
            self.assertEqual(body['max_tokens'],512);self.assertEqual(sum(segment['action_mask']),2)
            self.assertEqual(segment['action_mask'],[False]*len(case['input_ids'])+[True]*2)
            self.assertEqual(segment['old_logprobs'],[None]*len(case['input_ids'])+[-.2,-.3])
            self.assertEqual(segment['resum_segment_index'],index)

    def test_wrong_chat_terminal_prompt_and_request_binding_rejected(self):
        case,body,response,terminal=self.rows()
        for key,value in [('engine_request_id',response['id']+'-0'),('token_ids',[10]),('finish_reason','abort')]:
            wrong={**terminal,key:value}
            with self.assertRaises(ValueError):captured_segment(body,response,wrong,case)
        wrong=copy.deepcopy(response);wrong['prompt_token_ids'][0]+=1
        with self.assertRaises(ValueError):captured_segment(body,wrong,terminal,case)
        with self.assertRaises(ValueError):captured_segment({**body,'max_tokens':32},response,terminal,case)
        with self.assertRaises(ValueError):request_body(case,body['model'],'cmpl-old')

    def test_observed_distribution_requires_new_identity_and_adapter_epoch(self):
        old=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_native_density_v6/worker/base-ordinary_tool-sampler.json'
        witness=json.loads(json.loads(old.read_text())['response_utf8'])['results'][0]
        sample=json.loads((old.parent/'base-ordinary_tool-sample.json').read_text())
        response=json.loads(sample['response_utf8']);choice=response['choices'][0]
        prompt=sample['request']['prompt'];external='chatcmpl-e2b-'+'a'*32;internal=external+'-12345678'
        witness=copy.deepcopy(witness);witness['engine_request_id']=external;witness['internal_engine_request_id']=internal
        for step in witness['steps']:step['external_engine_request_id']=external;step['engine_request_id']=internal
        identity={'arithmetic_mode':ARITHMETIC,'sampler_contract':DENSITY,'head_dtype':'float32',
            'actor_worker_pid':witness['worker_pid'],'actor_uuid':witness['CUDA_VISIBLE_DEVICES'],
            'adapter_sha256':None,'actor_alias':'gemma-4-E2B-it','adapter_id':None}
        kwargs=dict(witness=witness,prompt_ids=prompt,returned_ids=choice['token_ids'],
            old_logprobs=choice['logprobs']['token_logprobs'],finish_reason=choice['finish_reason'],
            stop_reason=choice.get('stop_reason'),seed=sample['request']['seed'],identity=identity,request_id=external)
        self.assertEqual(validate_observed_density(**kwargs)['sampled_token_count'],32)
        for changed in ({**identity,'arithmetic_mode':'default_BF16_body_FP32_head_stable_selected_VJP_v3'},
                        {**identity,'adapter_sha256':'b'*64,'adapter_id':1,'actor_alias':'wrong-adapter'}):
            with self.assertRaises(ValueError):validate_observed_density(**{**kwargs,'identity':changed})
        changed=copy.deepcopy(witness);changed['steps'][0]['full_vocab_logits_byte_equal']=False
        with self.assertRaises(ValueError):validate_observed_density(**{**kwargs,'witness':changed})


if __name__=='__main__':unittest.main()
