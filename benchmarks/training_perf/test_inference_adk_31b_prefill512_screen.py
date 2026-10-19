import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import inference_adk_31b_prefill512_screen as screen
import test_inference_adk_31b_long_context_screen_v2 as fixtures


class Screen(unittest.TestCase):
    fixture=fixtures.LongContext.fixture

    def run_case(self,root,fault=None):
        spec=self.fixture(root);spec['pp_layer_partition']=[10]*6;calls=[]
        def post(port,route,payload):
            if route=='collective_rpc':
                rows=[dict(worker_rank=i,start_layer=i*10,end_layer=(i+1)*10,actual_layer_indices=list(range(i*10,(i+1)*10)),full_attention_indices=[j for j in range(i*10,(i+1)*10) if (j+1)%6==0],partition_env=','.join(['10']*6)) for i in range(6)]
                return dict(results=rows)
            mode=json.loads((root/'request_pipeline_mode.json').read_text());phase=mode['phase'];calls.append(phase)
            self.assertEqual((len(payload['prompt']),payload['seed'],payload['max_tokens']),(31489,42,128));self.assertFalse({'min_tokens','ignore_eos','answer','tests'}&payload.keys())
            actual=2048 if fault=='capacity_only' and phase=='native512' else mode['token_budget']
            with (root/'request_pipeline_steps.jsonl').open('a') as f:f.write(json.dumps(dict(**mode,total_tokens=actual,scheduled={'r':actual},pipeline_batches=7))+'\n')
            tokens=[1]*11;logs=[{str(i):-float(i) for i in range(5)} for _ in tokens]
            if fault=='logprob' and phase=='native512':logs[0]['0']=.001
            choice=dict(index=0,token_ids=tokens,text='####0' if fault=='public' else '####42',finish_reason='stop',logprobs=dict(top_logprobs=logs))
            return dict(choices=[choice],usage=dict(prompt_tokens=31489,completion_tokens=11,prompt_tokens_details=dict(cached_tokens=0)))
        with (patch.object(screen,'post',post),patch.object(screen,'urlopen',lambda *a,**kw:io.BytesIO(b'vllm:num_preemptions_total{engine="0"} 0\n')),
            patch.object(screen.prior.partition.original.pipeline.b1,'actual_workers',lambda _:[]),patch.object(screen,'wait_for_board_tail',lambda *a:dict(all_devices_bracketed=True))):
            if fault=='capacity_only':
                with self.assertRaises(ValueError):screen.screen([],dict(port=0,model='fixture'),root,None,clock=time.monotonic,spec=spec)
                return
            result=screen.screen([],dict(port=0,model='fixture'),root,None,clock=time.monotonic,spec=spec)
        self.assertFalse(result['full_candidate_quality_qualified']);self.assertFalse(result['sustained_50pct_qualified']);self.assertFalse(result['budget_exhausted'])
        if fault=='public':self.assertFalse(result['short_quality_screen_passed']);self.assertEqual(len(calls),1)
        elif fault=='logprob':self.assertFalse(result['short_quality_screen_passed']);self.assertEqual(len(calls),14)
        else:
            self.assertTrue(result['short_quality_screen_passed']);self.assertEqual(calls,[p for p,b in screen.PHASES for _ in range(7)])
            for phase,budget in screen.PHASES:
                value=json.loads((root/'prefill512_screen'/(phase+'.json')).read_text());self.assertEqual(len(value['responses']),6)

    def test_original32K_work_and_three_phases(self):
        with tempfile.TemporaryDirectory() as d:self.run_case(Path(d)/'valid')

    def test_preserve_first_public_or_frozen_failure_and_stop(self):
        with tempfile.TemporaryDirectory() as d:
            for fault in ('public','logprob'):
                with self.subTest(fault=fault):self.run_case(Path(d)/fault,fault)

    def test_capacity_only_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:self.run_case(Path(d)/'bad','capacity_only')


if __name__=='__main__':unittest.main()
