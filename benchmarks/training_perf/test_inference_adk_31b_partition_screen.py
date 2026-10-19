"""CPU protocol checks for the unadmitted heterogeneous PP screen."""
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import inference_adk_31b_partition_screen as screen
import test_inference_adk_31b_long_context_screen_v2 as fixtures


class PartitionScreen(unittest.TestCase):
    fixture=fixtures.LongContext.fixture

    def run_case(self,root,fault=None):
        spec=self.fixture(root);spec['pp_layer_partition']=[12,12,8,9,7,12];calls=[]
        def post(port,route,payload):
            if route=='collective_rpc':
                rows=[];start=0
                for rank,count in enumerate(spec['pp_layer_partition']):
                    end=start+count;rows.append(dict(worker_rank=rank,start_layer=start,end_layer=end,
                        actual_layer_indices=list(range(start,end)),full_attention_indices=[i for i in range(start,end) if (i+1)%6==0],
                        partition_env=','.join(map(str,spec['pp_layer_partition']))));start=end
                return dict(results=rows)
            phase=json.loads((root/'request_pipeline_mode.json').read_text())
            self.assertFalse(phase['isolated']);calls.append((phase['phase'],payload['prompt'][0]))
            self.assertEqual((len(payload['prompt']),payload['max_tokens'],payload['seed']),(31489,128,42))
            self.assertFalse({'ignore_eos','min_tokens','answer','tests'}&payload.keys())
            with (root/'request_pipeline_steps.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(**phase,total_tokens=1,scheduled={'r':1},pipeline_batches=6 if fault=='slots' else 7))+'\n')
            tokens=[1]*(10 if payload['prompt'][0]==15 else 11)
            logs=[{str(i):-float(i) for i in range(5)} for _ in tokens]
            repeat=phase['phase']=='partition_after'
            if fault=='repeat_logprob' and repeat:logs[0]['0']=.001
            choice=dict(index=0,token_ids=tokens,text='####0' if fault=='answer' else ('#### 42' if fault=='repeat_text' and repeat else '####42'),
                finish_reason='length' if fault=='stop' else 'stop',logprobs=dict(top_logprobs=logs))
            return dict(choices=[choice],usage=dict(prompt_tokens=31489,completion_tokens=len(tokens)+int(fault=='usage'),prompt_tokens_details=dict(cached_tokens=int(fault=='cache'))))
        metrics=lambda *a,**kw:io.BytesIO(('vllm:num_preemptions_total{engine="0"} '+str(int(fault=='preemption'))+'\n').encode())
        with patch.object(screen,'post',post),patch.object(screen,'urlopen',metrics),patch.object(screen.original.pipeline.b1,'actual_workers',lambda _:[]):
            if fault:
                with self.assertRaises(ValueError):screen.screen([],dict(port=0,model='fixture'),root,None,clock=time.monotonic,spec=spec)
                self.assertFalse((root/'summary.json').exists())
            else:
                result=screen.screen([],dict(port=0,model='fixture'),root,None,clock=time.monotonic,spec=spec)
                self.assertEqual((result['measured_responses'],result['warmup_responses']),(12,2))
                self.assertFalse(result['budget_exhausted']);self.assertFalse(result['full_candidate_quality_qualified']);self.assertFalse(result['sustained_50pct_qualified'])
                self.assertEqual(result['generated_token_counts']['partition_before'],[11,11,11,10,11,11])
                self.assertEqual(calls,[(p,i) for p in screen.PHASES for i in [12,12,13,14,15,16,17]])
                return result

    def test_original_natural_work_and_same_engine_repeat(self):
        with tempfile.TemporaryDirectory() as d:self.run_case(Path(d)/'valid')

    def test_quality_cache_preemption_repeat_and_slot_failures(self):
        with tempfile.TemporaryDirectory() as d:
            for fault in ('answer','cache','preemption','usage','stop','repeat_logprob','repeat_text','slots'):
                with self.subTest(fault=fault):self.run_case(Path(d)/fault,fault)

    def test_plan_hash_and_complete_positive_layer_partition(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);path=root/'plan.json'
            with patch.object(screen.original.pipeline,'contract',lambda _:None),patch.object(screen.original,'context',lambda _:None),patch.object(screen.original,'answers',lambda _:None):
                for counts in ([12,12,8,9,7,12],[10]*5,[10]*5+[9],[12,12,8,9,-1,20]):
                    path.write_text(json.dumps(dict(candidate_partition=counts)));witness=root/'observer.py';witness.write_text('')
                    spec=dict(partition_plan=str(path),partition_plan_sha256=screen.sha(path),pp_layer_partition=counts,
                        partition_witness_module=str(witness),partition_witness_module_sha256=screen.sha(witness),scheduler_module=str(root/'scheduler.py'))
                    if counts==[12,12,8,9,7,12]:screen.contract(spec)
                    else:
                        with self.assertRaises(ValueError):screen.contract(spec)
                spec['partition_plan_sha256']='0'*64
                with self.assertRaises(ValueError):screen.contract(spec)

    def test_loaded_native_layer_witness_rejects_missing_duplicate_or_wrong_arch_assignment(self):
        import copy
        counts=[12,12,8,9,7,12];rows=[];start=0
        for rank,count in enumerate(counts):
            end=start+count;rows.append(dict(worker_rank=rank,start_layer=start,end_layer=end,
                actual_layer_indices=list(range(start,end)),full_attention_indices=[i for i in range(start,end) if (i+1)%6==0],partition_env=','.join(map(str,counts))));start=end
        screen.verify_placement(rows,counts)
        for fault in ('missing','duplicate','layer'):
            changed=copy.deepcopy(rows)
            if fault=='missing':changed.pop()
            if fault=='duplicate':changed[1]['worker_rank']=0
            if fault=='layer':changed[0]['actual_layer_indices'].pop()
            with self.subTest(fault=fault),self.assertRaises(ValueError):screen.verify_placement(changed,counts)

    def test_shared_observer_teardown_closes_all_collectors(self):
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

    def test_worker_observer_reads_loaded_modules_without_running_model(self):
        from types import SimpleNamespace
        from inference_31b_partition_witness import PartitionWitness
        layer=type('Gemma4DecoderLayer',(),{})
        missing=type('PPMissingLayer',(),{})
        model=type('Gemma4Model',(),{})();model.start_layer=24;model.end_layer=32
        model.layers=[layer() if 24<=i<32 else missing() for i in range(60)]
        model.config=SimpleNamespace(layer_types=['full_attention' if (i+1)%6==0 else 'sliding_attention' for i in range(60)])
        wrapped=SimpleNamespace(modules=lambda:[model])
        worker=SimpleNamespace(rank=2,vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(
            tensor_parallel_size=1,pipeline_parallel_size=6,data_parallel_size=1)),model_runner=SimpleNamespace(get_model=lambda:wrapped))
        with patch.dict('os.environ',{'VLLM_PP_LAYER_PARTITION':'12,12,8,9,7,12'}):
            result=PartitionWitness.gemma31b_partition_witness(worker)
        self.assertEqual(result['actual_layer_indices'],list(range(24,32)));self.assertEqual(result['full_attention_indices'],[29])
        worker.vllm_config.parallel_config.tensor_parallel_size=2
        with self.assertRaises(ValueError):PartitionWitness.gemma31b_partition_witness(worker)


if __name__=='__main__':unittest.main()
