import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

PREP=Path(__file__).resolve().parents[1]/'inference_records/performance/31b_mfu50_20261018/preparation'
sys.path.insert(0,str(PREP))
from audit_completion_observer import verify_steps,server_phase_rates


class CompletionAudit(unittest.TestCase):
    def fixtures(self):
        native=[];completed=[];position=0
        for sequence in range(1,33):
            count=min(1024,31489-position) if position<31489 else 1
            end=min(position+count,31489);key='cmpl-fixture-0-suffix'
            native.append(dict(total_tokens=count,phase='completion_observed',isolated=False,pipeline_batches=7,token_budget=1024,
                monotonic_ns=sequence*10+1,scheduled={key:count}))
            completed.append(dict(sequence=sequence,phase='completion_observed',before_ns=sequence*10,ready_ns=sequence*10+2,
                scheduled_tokens=count,queries=[dict(request_id=key,prompt_tokens=31489,begin=position,end=end)]))
            position=end
        return native,completed,[dict(reply=dict(id='cmpl-fixture'))]

    def test_actual_native_steps_cover_original_prompt_and_match_returned_reply(self):
        report=verify_steps(*self.fixtures())
        self.assertTrue(report['verified']);self.assertEqual(report['original_uncached_queries'],31489)
        self.assertEqual(report['completed_steps'],32)

    def test_missing_completion_repeated_query_false_timestamp_and_foreign_reply_rejected(self):
        for fault in ('missing','duplicate','timestamp','foreign','count'):
            native,completed,responses=copy.deepcopy(self.fixtures())
            if fault=='missing':completed.pop()
            elif fault=='duplicate':completed[1]['queries'][0]['begin']=0
            elif fault=='timestamp':completed[0]['ready_ns']=native[0]['monotonic_ns']-1
            elif fault=='foreign':responses[0]['reply']['id']='cmpl-unrelated'
            elif fault=='count':native[0]['scheduled']['cmpl-fixture-0-suffix']-=1
            with self.subTest(fault=fault),self.assertRaises(AssertionError):verify_steps(native,completed,responses)

    def test_phase_rates_exclude_warmups_and_label_the_natural_final_response_scope(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            def metrics(count,prefill,decode):
                return dict(metrics={f'vllm:{k}{{engine="0"}}':v for k,v in dict(request_prefill_time_seconds_count=count,
                    request_decode_time_seconds_count=count,request_prefill_time_seconds_sum=prefill,request_decode_time_seconds_sum=decode).items()})
            (root/'after_warmup.metrics.json').write_text(json.dumps(metrics(6,12,3)))
            (root/'after.metrics.json').write_text(json.dumps(metrics(8,16,5)))
            replies=[dict(reply=dict(choices=[dict(token_ids=[1]*n)])) for n in [99]*6+[11,12]]
            report=server_phase_rates(root,replies)
            self.assertEqual(report['uncached_prompt_tokens'],2*31489)
            self.assertEqual(report['generated_tokens'],23)
            self.assertEqual(report['prefill_tokens_per_server_prefill_second'],2*31489/4)
            self.assertEqual(report['decode_queries_excluding_first_per_server_decode_second'],21/2)
            self.assertIn('spanning fixed end',report['scope'])


if __name__=='__main__':unittest.main()
