import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import inference_adk_31b_prefill_budget_screen as screen
import test_inference_adk_31b_long_context_screen_v2 as fixtures


class BudgetScreen(unittest.TestCase):
    fixture=fixtures.LongContext.fixture

    def run_case(self,root,fault=None):
        spec=self.fixture(root);spec['pp_layer_partition']=[12,12,8,9,7,12];calls=[]
        def post(port,route,payload):
            if route=='collective_rpc':
                rows=[];start=0
                for rank,count in enumerate(spec['pp_layer_partition']):
                    end=start+count;rows.append(dict(worker_rank=rank,start_layer=start,end_layer=end,actual_layer_indices=list(range(start,end)),
                        full_attention_indices=[i for i in range(start,end) if (i+1)%6==0],partition_env=','.join(map(str,spec['pp_layer_partition']))));start=end
                return dict(results=rows)
            mode=json.loads((root/'request_pipeline_mode.json').read_text());phase=mode['phase'];calls.append(phase)
            self.assertEqual((len(payload['prompt']),payload['seed'],payload['max_tokens']),(31489,42,128));self.assertFalse({'min_tokens','ignore_eos','answer','tests'}&payload.keys())
            budget=mode['token_budget'];actual=2048 if fault=='budget_witness' and phase=='budget1024' else budget
            with (root/'request_pipeline_steps.jsonl').open('a') as f:f.write(json.dumps(dict(**mode,total_tokens=actual,scheduled={'r':actual},pipeline_batches=6 if fault=='slots' else 7))+'\n')
            tokens=[1]*(10 if payload['prompt'][0]==15 else 11);logs=[{str(i):-float(i) for i in range(5)} for _ in tokens]
            if fault=='candidate_logprob' and phase=='budget1024':logs[0]['0']=.001
            choice=dict(index=0,token_ids=tokens,text='####0' if fault=='public_answer' else '####42',finish_reason='stop',logprobs=dict(top_logprobs=logs))
            return dict(choices=[choice],usage=dict(prompt_tokens=31489,completion_tokens=len(tokens),prompt_tokens_details=dict(cached_tokens=int(fault=='cache'))))
        def metrics(*a,**kw):
            return io.BytesIO((f'vllm:num_preemptions_total{{engine="0"}} {int(fault=="preemption")}\n'+f'vllm:fixture_completed_total{{engine="0"}} {len(calls)}\n').encode())
        with patch.object(screen,'post',post),patch.object(screen,'urlopen',metrics),patch.object(screen.partition.original.pipeline.b1,'actual_workers',lambda _:[]):
            if fault:
                with self.assertRaises(ValueError):screen.screen([],dict(port=0,model='fixture'),root,None,clock=time.monotonic,spec=spec)
                self.assertFalse((root/'summary.json').exists())
            else:
                result=screen.screen([],dict(port=0,model='fixture'),root,None,clock=time.monotonic,spec=spec)
                self.assertEqual((result['measured_responses'],result['warmup_responses']),(18,3));self.assertFalse(result['budget_exhausted'])
                self.assertFalse(result['sustained_50pct_qualified']);self.assertFalse(result['full_candidate_quality_qualified'])
                for phase,_ in screen.PHASES:
                    before=json.loads((root/'budget_screen'/(phase+'_before.metrics.json')).read_text())['metrics']
                    after=json.loads((root/'budget_screen'/(phase+'_after.metrics.json')).read_text())['metrics']
                    key=next(k for k in before if k.startswith('vllm:fixture_completed_total'))
                    self.assertEqual(after[key]-before[key],6)
                return result

    def test_actual_budgets_original_work_and_warmup_excluded_metrics(self):
        with tempfile.TemporaryDirectory() as d:self.run_case(Path(d)/'valid')

    def test_quality_cache_preemption_and_capacity_only_failures(self):
        with tempfile.TemporaryDirectory() as d:
            for fault in ('public_answer','candidate_logprob','cache','preemption','budget_witness','slots'):
                with self.subTest(fault=fault):self.run_case(Path(d)/fault,fault)

    def test_shared_observer_closes_with_complete_budget_summary(self):
        import inference_adk_metrics_10m as observer
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'valid';summary=self.run_case(root);closed=[]
            class Dummy:
                def __init__(self,*a,**kw):pass
                def start(self):pass
                def close(self):closed.append(True)
            def campaign(*a,clock):clock();return summary
            with patch.object(observer,'HardwareCollectors',Dummy),patch.object(observer,'Sampler',Dummy),patch.object(observer,'ServerSamples',Dummy),patch.object(observer,'wait_for_samples',lambda *a:None):
                observer.observe_campaign(campaign,[],dict(minutes=10,port=0),root,None,[])
            self.assertEqual(len(closed),3)

    def test_phase_rates_use_only_six_measured_requests(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);before={f'vllm:request_{kind}_time_seconds_{stat}{{engine="0"}}':value
                for kind in ('prefill','decode') for stat,value in (('count',1),('sum',2))}
            after={k:(7 if '_count{' in k else 14) for k in before}
            (root/'p_before.metrics.json').write_text(json.dumps(dict(metrics=before)));path=root/'p_after.metrics.json';path.write_text(json.dumps(dict(metrics=after)))
            result=screen.server_phase_rates(root,'p',[11,11,11,10,11,11])
            self.assertEqual(result['uncached_prefill_tokens_per_server_prefill_second'],188934/12)
            self.assertEqual(result['decode_queries_excluding_first_per_server_decode_second'],59/12)
            key=next(k for k in after if 'prefill_time_seconds_count' in k);after[key]=8;path.write_text(json.dumps(dict(metrics=after)))
            with self.assertRaises(ValueError):screen.server_phase_rates(root,'p',[11]*6)


if __name__=='__main__':unittest.main()
