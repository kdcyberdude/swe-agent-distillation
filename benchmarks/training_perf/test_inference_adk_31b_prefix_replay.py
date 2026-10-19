import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import inference_adk_31b_prefix_replay as replay


class Replay(unittest.TestCase):
    def run_case(self,root,fault=None):
        inputs=root/'inputs.jsonl';outputs=root/'outputs.jsonl';grades=root/'grades.jsonl'
        inputs.write_text(''.join(json.dumps(dict(dataset='gsm8k',index=i,prompt_token_ids=[i]*117))+'\n' for i in replay.INDICES))
        outputs.write_text(''.join(json.dumps(dict(dataset='gsm8k',index=i,token_ids=[1],text='####42'))+'\n' for i in replay.INDICES));grades.write_text(''.join(json.dumps(dict(dataset='gsm8k',index=i,passed=True))+'\n' for i in replay.INDICES))
        spec=dict(reference_requests=str(inputs),b1_reference=dict(outputs=str(outputs),grades=str(grades)),pp_layer_partition=[10]*6,serving_gpu_uuids=[]);calls=[]
        def post(port,route,payload):
            if route=='collective_rpc':return dict(results=[])
            mode=json.loads((root/'request_pipeline_mode.json').read_text());calls.append((mode,payload));i=payload['prompt'][0]
            self.assertEqual(payload,dict(model='fixture',prompt=[i]*117,add_special_tokens=False,temperature=0.,seed=42,max_tokens=512,return_token_ids=True))
            with (root/'request_pipeline_steps.jsonl').open('a') as f:f.write(json.dumps(dict(**mode,total_tokens=117,scheduled={'r':117},pipeline_batches=7))+'\n')
            wrong=fault=='public' and i==831;changed=fault=='repeat' and mode['phase']=='prefix_2' and i==831
            return dict(choices=[dict(index=0,token_ids=[2] if changed else [1],text='####0' if wrong else '####42',finish_reason='stop')],usage=dict(prompt_tokens=117,completion_tokens=1,prompt_tokens_details=dict(cached_tokens=int(fault=='cache'))))
        with (patch.object(replay,'post',post),patch.object(replay,'datasets',lambda _:dict(gsm8k=[dict(answer='####42')]*832)),
            patch.object(replay,'urlopen',lambda *a,**kw:io.BytesIO(b'vllm:num_preemptions_total{engine="0"} 0\n')),
            patch.object(replay.diagnostic.canary.target.partition,'verify_placement',lambda *a:None),patch.object(replay.diagnostic.canary.target.partition.original.pipeline.b1,'actual_workers',lambda _:[]),
            patch.object(replay,'wait_for_board_tail',lambda *a:dict(all_devices_bracketed=True))):
            if fault=='cache':
                with self.assertRaises(ValueError):replay.screen([],dict(port=0,model='fixture'),root,None,clock=time.monotonic,spec=spec)
                return
            result=replay.screen([],dict(port=0,model='fixture'),root,None,clock=time.monotonic,spec=spec)
        self.assertEqual([(m['token_budget'],p['prompt'][0]) for m,p in calls],[(b,i) for b in (1024,2048,1024) for i in replay.INDICES])
        self.assertEqual(len(result['grades']),21);self.assertEqual(result['all21_public_correct'],fault!='public');self.assertEqual(result['all_prefixes_token_text_finish_identical'],fault!='repeat')
        self.assertFalse(result['promoted']);self.assertFalse(result['full_quality_qualified']);self.assertFalse(result['sustained_50pct_qualified'])

    def test_exact_original_prefix_policy_and_complete_causal_observations(self):
        for fault in (None,'public','repeat'):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as d:self.run_case(Path(d),fault)

    def test_cached_work_rejected(self):
        with tempfile.TemporaryDirectory() as d:self.run_case(Path(d),'cache')


if __name__=='__main__':unittest.main()
