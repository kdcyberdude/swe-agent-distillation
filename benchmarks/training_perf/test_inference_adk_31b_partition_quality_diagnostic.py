import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import inference_adk_31b_partition_quality_diagnostic as diagnostic


class Diagnostic(unittest.TestCase):
    def run_case(self,root,wrong=False,bound=False):
        prompt=[9]*149;inputs=root/'inputs.jsonl';outputs=root/'outputs.jsonl';grades=root/'grades.jsonl'
        base=dict(dataset='gsm8k',index=831)
        inputs.write_text(json.dumps(dict(**base,prompt_token_ids=prompt))+'\n');outputs.write_text(json.dumps(dict(**base,token_ids=[1],text='####42'))+'\n');grades.write_text(json.dumps(dict(**base,passed=True))+'\n')
        spec=dict(reference_requests=str(inputs),b1_reference=dict(outputs=str(outputs),grades=str(grades)),pp_layer_partition=[10]*6,serving_gpu_uuids=[])
        calls=[]
        def post(port,route,payload):
            if route=='collective_rpc':return dict(results=[])
            mode=json.loads((root/'request_pipeline_mode.json').read_text());calls.append((mode,payload))
            self.assertEqual(payload,dict(model='fixture',prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=512,return_token_ids=True))
            with (root/'request_pipeline_steps.jsonl').open('a') as f:f.write(json.dumps(dict(**mode,total_tokens=1024 if bound else 149,scheduled={'r':149},pipeline_batches=7))+'\n')
            return dict(choices=[dict(index=0,token_ids=[1],text='####0' if wrong else '####42',finish_reason='stop')],usage=dict(prompt_tokens=149,completion_tokens=1,prompt_tokens_details=dict(cached_tokens=0)))
        with (patch.object(diagnostic,'post',post),patch.object(diagnostic,'datasets',lambda _:dict(gsm8k=[dict(answer='####42')]*832)),
            patch.object(diagnostic,'urlopen',lambda *a,**kw:io.BytesIO(b'vllm:num_preemptions_total{engine="0"} 0\n')),
            patch.object(diagnostic.canary.target.partition,'verify_placement',lambda *a:None),patch.object(diagnostic.canary.target.partition.original.pipeline.b1,'actual_workers',lambda _:[]),
            patch.object(diagnostic,'wait_for_board_tail',lambda *a:dict(all_devices_bracketed=True))):
            if bound:
                with self.assertRaises(ValueError):diagnostic.screen([],dict(port=0,model='fixture'),root,None,clock=time.monotonic,spec=spec)
                return
            result=diagnostic.screen([],dict(port=0,model='fixture'),root,None,clock=time.monotonic,spec=spec)
        self.assertEqual([mode['token_budget'] for mode,payload in calls],[2048,1024,2048,1024]);self.assertEqual(len(calls),4)
        self.assertEqual(result['all_four_public_correct'],not wrong);self.assertTrue(result['all_four_token_text_finish_identical']);self.assertTrue(result['budget_never_binds'])
        self.assertFalse(result['full_quality_qualified']);self.assertFalse(result['sustained_50pct_qualified'])

    def test_original_policy_and_all_four_causal_observations_even_when_wrong(self):
        for wrong in (False,True):
            with self.subTest(wrong=wrong),tempfile.TemporaryDirectory() as d:self.run_case(Path(d),wrong)

    def test_reject_a_bound_budget_as_nonisolating(self):
        with tempfile.TemporaryDirectory() as d:self.run_case(Path(d),bound=True)


if __name__=='__main__':unittest.main()
