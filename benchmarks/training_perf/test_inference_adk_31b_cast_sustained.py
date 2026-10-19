import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import inference_adk_31b_cast_sustained as controller


class FixedWindow(unittest.TestCase):
    def execute(self, root, lost=False):
        original=controller.quality.policy.base.replay.diagnostic.canary.target.partition.original
        model=root/'model';model.mkdir();(model/'config.json').write_text('{}')
        inputs={i:dict(prompt_token_ids=[i]*31489) for i in range(6)};steps=[];calls=[];now=0
        def ns():
            nonlocal now
            now+=10**9;return now
        def post(port,route,payload):
            if route=='collective_rpc':return dict(results=[])
            index=payload['prompt'][0];calls.append(index)
            self.assertEqual(payload,dict(model='fixture',prompt=inputs[index]['prompt_token_ids'],add_special_tokens=False,
                temperature=0.,seed=42,max_tokens=128,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5))
            steps.append(dict(sequence=len(calls),before_ns=now,ready_ns=now+1,queries=[dict(request_id=str(len(calls)),prompt_tokens=31489,begin=0,end=31489)]))
            (root/'completed_model_steps.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in steps))
            return dict(choices=[dict(text='answer',token_ids=[1],finish_reason='stop')])
        ledger=dict(model_type='gemma4_text',projections_per_query=10,attention=[])
        spec=dict(serving_gpu_uuids=[],pp_layer_partition=[],completion_window_seconds=12,overrides=dict(model_dir=str(model)))
        with patch.object(original,'INDICES',tuple(range(6))),patch.object(original,'context',return_value=(inputs,{i:{} for i in range(6)})),patch.object(original,'answers',return_value={i:0 for i in range(6)}),patch.object(original,'validated',return_value=dict(public_grader_passed=not lost)),patch.object(original.pipeline.b1,'actual_workers',return_value=[]),patch.object(controller.quality.policy,'verify_policy'),patch.object(controller.quality.policy.base.replay.diagnostic.canary.target.partition,'verify_placement'),patch.object(controller,'post',post),patch.object(controller,'matched',return_value=True),patch.object(controller,'urlopen',side_effect=lambda *a,**kw:io.BytesIO(b'vllm:num_preemptions_total{engine="0"} 0\n')),patch.object(controller.time,'monotonic_ns',ns),patch.object(controller,'coefficients',return_value=ledger),patch.object(controller,'wait_for_board_tail',return_value={}):
            if lost:
                with self.assertRaisesRegex(ValueError,'answer lost'):
                    controller.screen([],dict(model='fixture',port=0),root,None,clock=lambda:0,spec=spec)
                self.assertEqual(calls,[0]);self.assertTrue((root/'completion_screen/responses.jsonl').exists());return
            result=controller.screen([],dict(model='fixture',port=0),root,None,clock=lambda:40,spec=spec)
        fixed=json.loads((root/'completion_screen/fixed_window.json').read_text())
        self.assertEqual(fixed['end_monotonic_ns']-fixed['start_monotonic_ns'],12*10**9)
        self.assertEqual(calls[:6],list(range(6)));self.assertEqual(calls[6:],[0,1,2,3])
        self.assertEqual(result['warmup_responses'],6);self.assertEqual(len(result['fixed_windows']),1)
        self.assertFalse(result['sustained_50pct_qualified']);self.assertFalse(result['full_quality_qualified'])
        self.assertEqual(result['fixed_windows'][0]['bounds']['prefill_FLOPs_lower'],4*31489*10)

    def test_fixed_interval_excludes_warmup_and_finishes_natural_straddling_reply(self):
        with tempfile.TemporaryDirectory() as name:self.execute(Path(name))

    def test_public_loss_stops_and_preserves_first_reply(self):
        with tempfile.TemporaryDirectory() as name:self.execute(Path(name),True)

    def test_sustained_interval_reports_all_ten_fixed_minutes_including_idle(self):
        start=123*10**9;ledger=dict(model_type='gemma4_text',projections_per_query=10,attention=[])
        steps=[dict(sequence=1,before_ns=start+1,ready_ns=start+2,queries=[dict(begin=0,end=1)])]
        windows=controller.fixed_windows(steps,ledger,start,600)
        self.assertEqual(len(windows),11)
        self.assertEqual(windows[0]['bounds']['wall_seconds'],600)
        self.assertEqual([w['name'] for w in windows[1:]],[f'minute{i+1}' for i in range(10)])
        self.assertTrue(all(w['bounds']['wall_seconds']==60 for w in windows[1:]))
        self.assertEqual(sum(w['bounds']['prefill_FLOPs_lower'] for w in windows[1:]),10)
        self.assertTrue(all(w['bounds']['prefill_FLOPs_lower']==0 for w in windows[2:]))


if __name__=='__main__':unittest.main()
