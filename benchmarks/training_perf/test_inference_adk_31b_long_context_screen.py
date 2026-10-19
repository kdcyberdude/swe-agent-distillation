"""CPU protocol regressions for original near32K native/isolated/native work."""
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import inference_adk_31b_long_context_screen as screen


class LongContext(unittest.TestCase):
    def fixture(self,root):
        root.mkdir();paths={key:root/(key+'.jsonl') for key in ('inputs','outputs','grades')}
        paths['inputs'].write_text(''.join(json.dumps(dict(dataset='retrieval',index=i,prompt_token_ids=[i]*31489))+'\n' for i in screen.INDICES))
        paths['outputs'].write_text(''.join(json.dumps(dict(dataset='retrieval',index=i,token_ids=[1]*11,text='fixture',finish_reason='stop'))+'\n' for i in screen.INDICES))
        paths['grades'].write_text(''.join(json.dumps(dict(dataset='retrieval',index=i,passed=True))+'\n' for i in screen.INDICES))
        return dict(reference_requests=str(paths['inputs']),b1_reference=dict(outputs=str(paths['outputs']),grades=str(paths['grades'])),
            long_context_sources_sha256={str(p):screen.sha(p) for p in paths.values()},serving_gpu_uuids=[])

    def run_case(self,root,fault=None):
        spec=self.fixture(root);lock=threading.Lock();active=0;calls=[];peaks={}
        def post(port,route,payload):
            nonlocal active
            self.assertEqual((payload['max_tokens'],payload['seed'],payload['temperature']),(128,42,0))
            self.assertEqual(len(payload['prompt']),31489)
            self.assertFalse({'ignore_eos','min_tokens','answer','tests'}&payload.keys())
            mode=json.loads((root/'request_pipeline_mode.json').read_text());phase=mode['phase']
            with lock:
                calls.append((phase,payload['prompt'][0]));active+=1;peaks[phase]=max(peaks.get(phase,0),active)
                with (root/'request_pipeline_steps.jsonl').open('a') as stream:
                    scheduled={'r':1,'extra':1} if fault=='mixed_batch' and mode['isolated'] else {'r':1}
                    stream.write(json.dumps(dict(phase=phase,isolated=mode['isolated'],total_tokens=1,scheduled=scheduled,pipeline_batches=7))+'\n')
            time.sleep(.004)
            with lock:active-=1
            tokens=[1]*11
            if fault=='truncated':tokens.pop()
            lp=[{str(i):-float(i) for i in range(5)} for _ in tokens]
            if (fault=='candidate_logprob' and phase=='isolated6') or (fault=='native_repeat' and phase=='native_after'):lp[0]['0']=.001
            choice=dict(index=0,token_ids=tokens,text='different' if fault=='original_output' else 'fixture',
                finish_reason='length' if fault=='forced_stop' else 'stop',logprobs=dict(top_logprobs=lp))
            return dict(choices=[choice],usage=dict(prompt_tokens=31489,completion_tokens=len(tokens),prompt_tokens_details=dict(cached_tokens=int(fault=='cache'))))
        metrics=lambda *a,**kw:io.BytesIO(('vllm:num_preemptions_total{engine="0"} '+str(int(fault=='preemption'))+'\n').encode())
        with patch.object(screen,'post',post),patch.object(screen,'urlopen',metrics),patch.object(screen.pipeline.b1,'actual_workers',lambda _:[]):
            if fault:
                with self.assertRaises(ValueError):screen.screen([],dict(port=0,model='fixture'),root,None,clock=time.monotonic,spec=spec)
                self.assertFalse((root/'summary.json').exists())
            else:
                result=screen.screen([],dict(port=0,model='fixture'),root,None,clock=time.monotonic,spec=spec)
                self.assertEqual((result['measured_responses'],result['warmup_responses']),(18,3))
                self.assertEqual(peaks,dict(native_before=1,isolated6=6,native_after=1))
                self.assertFalse(result['sustained_50pct_qualified']);self.assertFalse(result['full_candidate_quality_qualified'])
                for phase,_ in screen.PHASES:
                    self.assertEqual([i for p,i in calls if p==phase], [12]+list(screen.INDICES))
            return calls

    def test_original_work_natural_stopping_parallelism_and_no_promotion(self):
        with tempfile.TemporaryDirectory() as d:self.run_case(Path(d)/'valid')

    def test_failures_do_not_produce_success_or_gain(self):
        with tempfile.TemporaryDirectory() as d:
            for fault in ('cache','preemption','truncated','original_output','forced_stop','candidate_logprob','native_repeat','mixed_batch'):
                with self.subTest(fault=fault):
                    calls=self.run_case(Path(d)/fault,fault)
                    if fault in ('cache','truncated','original_output','forced_stop'):self.assertEqual(len(calls),1)
                    if fault=='preemption':self.assertEqual(len(calls),0)
                    if fault=='candidate_logprob':self.assertTrue(all(p!='native_after' for p,i in calls))

    def test_contract_rejects_changed_prompt_or_original_grade(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'contract';spec=self.fixture(root)
            path=Path(spec['reference_requests']);rows=[json.loads(l) for l in path.read_text().splitlines()]
            rows[0]['prompt_token_ids'].pop();path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaises(ValueError):screen.context(spec)
            spec['long_context_sources_sha256'][str(path)]=screen.sha(path)
            with self.assertRaises(ValueError):screen.context(spec)


if __name__=='__main__':unittest.main()
