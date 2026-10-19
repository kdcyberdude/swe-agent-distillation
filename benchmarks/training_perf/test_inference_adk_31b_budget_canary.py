import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import inference_adk_31b_budget_canary as canary


class Canary(unittest.TestCase):
    def fixture(self,root,prompt_tokens=1100):
        root.mkdir();inputs=root/'inputs.jsonl';outputs=root/'outputs.jsonl';grades=root/'grades.jsonl'
        inputs.write_text(''.join(json.dumps(dict(dataset=k,index=i,prompt_token_ids=[i]*prompt_tokens))+'\n' for k,i in canary.CANARIES))
        outputs.write_text(''.join(json.dumps(dict(dataset=k,index=i,token_ids=[1,2],text='####42' if k=='gsm8k' else 'def f(): return 42',finish_reason='stop'))+'\n' for k,i in canary.CANARIES))
        grades.write_text(''.join(json.dumps(dict(dataset=k,index=i,passed=True))+'\n' for k,i in canary.CANARIES))
        return dict(reference_requests=str(inputs),b1_reference=dict(outputs=str(outputs),grades=str(grades)),docker_image='fixture',serving_gpu_uuids=[],pp_layer_partition=[12,12,8,9,7,12])

    def run_case(self,root,fault=None,prompt_tokens=1100):
        spec=self.fixture(root,prompt_tokens);calls=[]
        def post(port,route,payload):
            if route=='collective_rpc':
                rows=[];start=0
                for rank,count in enumerate(spec['pp_layer_partition']):
                    end=start+count;rows.append(dict(worker_rank=rank,start_layer=start,end_layer=end,actual_layer_indices=list(range(start,end)),
                        full_attention_indices=[i for i in range(start,end) if (i+1)%6==0],partition_env=','.join(map(str,spec['pp_layer_partition']))));start=end
                return dict(results=rows)
            calls.append(payload);self.assertEqual((payload['seed'],payload['temperature']),(42,0));self.assertFalse({'min_tokens','ignore_eos','answer','tests'}&payload.keys())
            mode=json.loads((root/'request_pipeline_mode.json').read_text());self.assertEqual(mode,dict(phase='quality_canary',isolated=False,token_budget=1024))
            scheduled=min(1024,prompt_tokens)
            with (root/'request_pipeline_steps.jsonl').open('a') as f:f.write(json.dumps(dict(**mode,total_tokens=scheduled,scheduled={'r':scheduled},pipeline_batches=7))+'\n')
            code=payload['max_tokens']==1024;tokens=[5,6] if fault=='repeat' and len(calls)==16 else [3,4]
            text='def f(): return 42' if code else ('####0' if fault=='loss' else '#### 42')
            return dict(choices=[dict(index=0,token_ids=tokens,text=text,finish_reason='stop')],usage=dict(prompt_tokens=prompt_tokens,completion_tokens=2,prompt_tokens_details=dict(cached_tokens=int(fault=='cache'))))
        data=dict(gsm8k=[dict(answer='####42') for _ in range(1319)],humaneval=[dict(entry_point='f',test='host-only') for _ in range(164)])
        with (patch.object(canary,'post',post),patch.object(canary,'urlopen',lambda *a,**kw:io.BytesIO(b'vllm:num_preemptions_total{engine="0"} 0\n')),
            patch.object(canary,'datasets',lambda _:data),patch.object(canary,'sandbox',lambda *a:True),patch.object(canary,'code_answer',lambda text,item:text),
            patch.object(canary,'wait_for_board_tail',lambda *a:dict(all_devices_bracketed=True)),patch.object(canary.target.partition.original.pipeline.b1,'actual_workers',lambda _:[])):
            if fault=='cache':
                with self.assertRaises(ValueError):canary.screen([],dict(port=0,model='fixture'),root,None,clock=time.monotonic,spec=spec)
                self.assertFalse((root/'summary.json').exists());return
            result=canary.screen([],dict(port=0,model='fixture'),root,None,clock=time.monotonic,spec=spec)
        self.assertFalse(result['full_quality_qualified']);self.assertFalse(result['sustained_50pct_qualified']);self.assertFalse(result['budget_exhausted'])
        if fault=='loss':self.assertFalse(result['short_canary_passed']);self.assertEqual(len(calls),1);self.assertEqual(result['native_correct_candidate_incorrect'],[dict(dataset='gsm8k',index=85)])
        elif fault=='repeat':self.assertFalse(result['short_canary_passed']);self.assertEqual(len(calls),16);self.assertTrue(result['repeat_mismatches'])
        else:
            self.assertTrue(result['short_canary_passed']);self.assertEqual(len(calls),30)
            self.assertEqual(result['actual_full_1K_batches_observed'],prompt_tokens>=1024)

    def test_original_natural_caps_public_regrading_and_repeat(self):
        with tempfile.TemporaryDirectory() as d:self.run_case(Path(d)/'valid')

    def test_short_prompts_preserve_quality_without_filling_a_1K_batch(self):
        with tempfile.TemporaryDirectory() as d:self.run_case(Path(d)/'short',prompt_tokens=461)

    def test_invalid_actual_cap_or_pipeline_execution_remains_rejected(self):
        valid=dict(isolated=False,token_budget=1024,total_tokens=461,scheduled={'r':461},pipeline_batches=7)
        for update in (dict(token_budget=2048),dict(total_tokens=1025),dict(pipeline_batches=6),dict(isolated=True),dict(scheduled={'r':1,'s':460})):
            with self.subTest(update=update),self.assertRaises(ValueError):canary.verify_steps([valid|update])

    def test_stop_first_quality_loss_instability_and_cached_work(self):
        with tempfile.TemporaryDirectory() as d:
            for fault in ('loss','repeat','cache'):
                with self.subTest(fault=fault):self.run_case(Path(d)/fault,fault)

    def test_quality_only_gate_requires_complete_candidate_but_does_not_promote_control_energy(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'contract';spec=self.fixture(root);manifest=root/'manifest.json'
            manifest.write_text(json.dumps(dict(native_full_quality_qualified=True,original_cases=1501,qualified_B1_correct_cases=1458)))
            spec['b1_reference'].update(manifest=str(manifest),sha256={str(p):canary.sha(p) for p in (manifest,Path(spec['b1_reference']['outputs']),Path(spec['b1_reference']['grades']))})
            path=root/'short.json';proof=dict(short_screen_passed=False,short_quality_screen_passed=True,actual_native_1024_batches_verified=True,conservative_gain=1.12,
                measurements=dict(budget1024=dict(useful_BF16_reference_MFU_pct=51.6,hardware=dict(all_six_DRAM_PCIe_coverage_passed=True),power_energy=dict(min_power_coverage=1))))
            with patch.object(canary.target,'contract',lambda _:None):
                path.write_text(json.dumps(proof));spec.update(budget_short_screen=str(path),budget_short_screen_sha256=canary.sha(path));canary.contract(spec)
                self.assertFalse(proof['short_screen_passed'])
                proof['measurements']['budget1024']['power_energy']['min_power_coverage']=.98;path.write_text(json.dumps(proof));spec['budget_short_screen_sha256']=canary.sha(path)
                with self.assertRaises(ValueError):canary.contract(spec)


if __name__=='__main__':unittest.main()
