import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import test_inference_adk_31b_prefill_budget_screen as fixtures

PATH=Path(__file__).resolve().parents[1]/'inference_records/performance/31b_mfu50_20261018/preparation/audit_prefill_budget.py'
sys.path.insert(0,str(PATH.parent));loader=importlib.util.spec_from_file_location('budget_audit_CPU',PATH);audit=importlib.util.module_from_spec(loader);loader.loader.exec_module(audit)


class BudgetAudit(unittest.TestCase):
    def fixture(self,root):
        fixtures.BudgetScreen().run_case(root)
        spec=dict(reference_requests=str(root/'inputs.jsonl'),datasets=[dict(name='retrieval',path=str(root/'public.jsonl'),sha256=audit.sha(root/'public.jsonl'))],
            overrides=dict(model='fixture'),pp_layer_partition=[12,12,8,9,7,12],
            long_context_sources_sha256={str(root/name):audit.sha(root/name) for name in ('inputs.jsonl','outputs.jsonl','grades.jsonl')})
        for path in (root/'budget_screen').glob('*.metrics.json'):
            value=json.loads(path.read_text());count=next(v for k,v in value['metrics'].items() if k.startswith('vllm:fixture_completed_total'))
            for kind,seconds in (('prefill',2),('decode',3)):
                value['raw']+=f'vllm:request_{kind}_time_seconds_count{{engine="0"}} {count}\n'+f'vllm:request_{kind}_time_seconds_sum{{engine="0"}} {count*seconds}\n'
            value['metrics']=audit.parse_metrics(value['raw']);path.write_text(json.dumps(value))
        measurements={}
        for phase in audit.PHASES:
            row=json.loads((root/'budget_screen'/(phase+'.json')).read_text());elapsed=row['end_monotonic']-row['start_monotonic'];work=13332845272104960
            measurements[phase]=dict(wall_seconds=elapsed,useful_FLOPs=work,useful_BF16_reference_MFU_pct=100*work/(elapsed*1124.1e12),
                uncached_prefill_tokens_per_full_wall_second=188934/elapsed,output_tokens_per_full_wall_second=65/elapsed,decode_queries_excluding_first_per_full_wall_second=59/elapsed,
                server_phase_rates=dict(measured_requests=6,uncached_prefill_tokens_per_server_prefill_second=188934/12,decode_queries_excluding_first_per_server_decode_second=59/18))
        return spec,measurements

    def test_replay21_controller_files_actual_caps_and_measured_only_rates(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'valid';spec,measurements=self.fixture(root);result=audit.evaluate(root,spec,measurements)
            self.assertTrue(result['short_quality_screen_passed']);self.assertTrue(result['actual_native_1024_batches_verified'])
            self.assertFalse(result['full_candidate_quality_qualified']);self.assertFalse(result['sustained_50pct_qualified'])

    def test_reject_wrong_work_phase_rate_and_capacity_only_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'invalid';spec,measurements=self.fixture(root)
            changed=copy.deepcopy(measurements);changed['budget1024']['useful_FLOPs']+=1
            with self.assertRaises(ValueError):audit.evaluate(root,spec,changed)
            changed=copy.deepcopy(measurements);changed['budget1024']['server_phase_rates']['decode_queries_excluding_first_per_server_decode_second']+=1
            with self.assertRaises(ValueError):audit.evaluate(root,spec,changed)
            path=root/'request_pipeline_steps.jsonl';rows=[json.loads(l) for l in path.read_text().splitlines()]
            for row in rows:
                if row['phase']=='budget1024':row['total_tokens']=2048
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaises(ValueError):audit.evaluate(root,spec,measurements)

    def test_correct_public_answer_does_not_relax_frozen_policy_gate(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'invalid';spec,measurements=self.fixture(root);path=root/'budget_screen/responses.jsonl';rows=[json.loads(l) for l in path.read_text().splitlines()]
            row=next(r for r in rows if r['phase']=='budget1024' and not r['warmup']);row['reply']['choices'][0]['text']='#### 42'
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaises(ValueError):audit.evaluate(root,spec,measurements)


if __name__=='__main__':unittest.main()
