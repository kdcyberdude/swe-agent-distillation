import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import inference_adk_31b_singleton_fit as singleton


class Singleton(unittest.TestCase):
    def test_native_command_changes_only_declared_topology_capacity_and_observer(self):
        base=['/usr/bin/python3','-m','vllm.entrypoints.openai.api_server','--model','/model','--pipeline-parallel-size','6','--gpu-memory-utilization','0.8',
            '--max-num-seqs','6','--dtype','bfloat16','--kv-cache-dtype','auto','--max-model-len','32768','--scheduler-cls','isolated','--profiler-config','fixture']
        before=list(base);command=singleton.server_command(base);self.assertEqual(base,before)
        self.assertEqual(command,base[:6]+['1','--gpu-memory-utilization','0.9','--max-num-seqs','1','--dtype','bfloat16','--kv-cache-dtype','auto','--max-model-len','32768','--worker-extension-cls','inference_31b_singleton_witness.SingletonWitness'])

    def run_prefix(self,name,fault=None):
        root=Path(name);inputs=root/'inputs.jsonl';outputs=root/'outputs.jsonl';grades=root/'reference_grades.jsonl'
        keys=[('gsm8k',i) for i in singleton.INDICES]+[('retrieval',12)]
        inputs.write_text(''.join(json.dumps(dict(dataset=k,index=i,prompt_token_ids=[i]*(31489 if k=='retrieval' else 117)))+'\n' for k,i in keys))
        outputs.write_text(''.join(json.dumps(dict(dataset=k,index=i,token_ids=[1],text='####42'))+'\n' for k,i in keys));grades.write_text(''.join(json.dumps(dict(dataset=k,index=i,passed=True))+'\n' for k,i in keys))
        spec=dict(reference_requests=str(inputs),b1_reference=dict(outputs=str(outputs),grades=str(grades)),port=0,model_name='fixture',gpu_uuid='leased');calls=[]
        def post(port,route,payload):
            if route=='collective_rpc':return dict(results=[])
            calls.append(payload);index=payload['prompt'][0]
            self.assertEqual(payload,dict(model='fixture',prompt=[index]*len(payload['prompt']),add_special_tokens=False,temperature=0.,seed=42,max_tokens=128 if len(payload['prompt'])==31489 else 512,return_token_ids=True))
            wrong=fault=='loss' and index==340;changed=fault=='repeat' and len(calls)==8
            return dict(choices=[dict(index=0,token_ids=[2] if changed else [1],text='####0' if wrong else '####42',finish_reason='stop')],usage=dict(prompt_tokens=len(payload['prompt']),completion_tokens=1,prompt_tokens_details=dict(cached_tokens=int(fault=='cache'))))
        with patch.object(singleton,'post',post),patch.object(singleton,'verify_witness'),patch.object(singleton,'metrics'),patch.object(singleton,'wait_for_board_tail',return_value=dict(all_devices_bracketed=True)),patch.object(singleton,'datasets',return_value=dict(gsm8k=[dict(answer='####42')]*832,retrieval=[dict(answer='####42')]*18)):
            if fault=='cache':
                with self.assertRaises(ValueError):singleton.screen(spec,root)
                self.assertEqual(len(calls),1);self.assertTrue((root/'quality/responses.jsonl').exists());return
            result=singleton.screen(spec,root)
        expected=3 if fault=='loss' else 8 if fault=='repeat' else 15
        self.assertEqual(len(calls),expected);self.assertEqual(result['responses'],expected)
        self.assertEqual([p['prompt'][0] for p in calls],list(singleton.INDICES)*2+[12] if fault is None else (list(singleton.INDICES)*2)[:expected])
        self.assertEqual(result['long_context_passed'],fault is None);self.assertEqual(result['stopped_on_first_quality_loss'],fault is not None)
        self.assertFalse(result['full_quality_qualified']);self.assertFalse(result['sustained_50pct_qualified'])

    def test_original_sensitive_prefix_twice_before_original_long_prompt(self):
        with tempfile.TemporaryDirectory() as name:self.run_prefix(name)

    def test_first_public_loss_or_repeat_change_stops_before_long_context(self):
        for fault in ('loss','repeat'):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as name:self.run_prefix(name,fault)

    def test_cached_work_is_rejected_with_partial_response_retained(self):
        with tempfile.TemporaryDirectory() as name:self.run_prefix(name,'cache')


if __name__=='__main__':unittest.main()
