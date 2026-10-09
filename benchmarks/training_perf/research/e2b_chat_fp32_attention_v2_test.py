"""Source rendering normalization and pure failure-prefix reader checks."""
import copy
import hashlib
import json
from pathlib import Path
import unittest

from e2b_chat_fp32_attention_v1_protocol import captured_segment,request_body
from e2b_chat_fp32_attention_v2_readout import detailed

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_chat_FP32_attention_density_v1'


class ChatRendering(unittest.TestCase):
    def test_source_normalization_reproduces_actual_tokenize(self):
        fixture=json.loads((HERE/'e2b_chat_fp32_attention_v2_inputs.json').read_text())
        raw=json.loads((JOB/'worker/base-ordinary_tool-tokenize.json').read_text())
        self.assertEqual(fixture['cases'][0]['input_ids'],json.loads(raw['response_utf8'])['tokens'])
        self.assertEqual(fixture['source_flat_fixture_sha256'],hashlib.sha256((HERE/'e2b_actor_density_v1_inputs.json').read_bytes()).hexdigest())
        for case,length,index in zip(fixture['cases'],(92,113),(20,26)):
            ids=case['input_ids'];self.assertEqual(len(ids),length);self.assertEqual(ids[index],236743)
            self.assertEqual(ids[:index]+ids[index+1:],case['legacy_flat_HF_input_ids'])
            self.assertEqual(case['prompt_action_mask'],[False]*length)
            self.assertEqual([m['content'][0]['text'] for m in case['CPU_normalized_messages']],
                [m['content'] for m in case['messages']])

    def test_actual_chat_mask_uses_new_rendered_positions(self):
        case=json.loads((HERE/'e2b_chat_fp32_attention_v2_inputs.json').read_text())['cases'][1]
        body=request_body(case,'e2b-density-sft-nonzero-v1','e2b-'+'a'*32);external='chatcmpl-'+body['request_id']
        response={'id':external,'model':body['model'],'prompt_token_ids':case['input_ids'],
            'choices':[{'token_ids':[10],'logprobs':{'content':[{'token':'token_id:10','logprob':-.2}]},
                'finish_reason':'stop','stop_reason':None,'message':{}}],
            'usage':{'prompt_tokens':113,'completion_tokens':1,'total_tokens':114}}
        terminal={'kind':'e2b_actual_engine_terminal_v1','finished':True,'model':body['model'],
            'request_id':external,'engine_request_id':external,'choice_index':0,
            'prompt_token_ids':case['input_ids'],'token_ids':[10],'finish_reason':'stop','stop_reason':None}
        segment=captured_segment(body,response,terminal,case)
        self.assertEqual(segment['action_mask'],[False]*113+[True]);self.assertEqual(segment['resum_segment_index'],1)
        wrong=copy.deepcopy(response);wrong['prompt_token_ids']=case['legacy_flat_HF_input_ids']
        with self.assertRaises(ValueError):captured_segment(body,wrong,terminal,case)

    def test_reader_is_pure_and_preserves_failed_zero_call_prefix(self):
        before={str(p):p.stat().st_mtime_ns for p in JOB.rglob('*') if p.is_file()}
        report=detailed(JOB)
        self.assertEqual(report['status'],'failed');self.assertEqual(report['completed_rows'],0)
        self.assertFalse(report['representative_two_chat_density_supported']);self.assertFalse(report['native_density_passed'])
        self.assertEqual(report['request_max_tokens'],512);self.assertTrue(report['owned_cleanup_verified'])
        self.assertEqual(report['realized_FP32_head']['realized_head_dtype'],'torch.float32')
        self.assertEqual(report['actor_recipe']['math_overrides'][3],'e2b_cycle_runtime_witness_v1.CycleWitness')
        self.assertEqual(before,{str(p):p.stat().st_mtime_ns for p in JOB.rglob('*') if p.is_file()})


if __name__=='__main__':unittest.main()
