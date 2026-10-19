from pathlib import Path
import contextlib
import datetime
import io
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

PREP=Path(__file__).resolve().parents[1]/'inference_records/performance/31b_mfu50_20261018/preparation'
sys.path.insert(0,str(PREP))
import continue_cast_quality as controller
from continue_cast_quality import selection


class Continuation(unittest.TestCase):
    def fixture(self,n):
        cases=[dict(dataset='gsm8k',zero_based_dataset_index=i) for i in range(1319)]
        cases += [dict(dataset='humaneval',zero_based_dataset_index=i) for i in range(164)]
        cases += [dict(dataset='retrieval',zero_based_dataset_index=i) for i in range(18)]
        plan=dict(proposed_shards=[dict(cases=cases[i:i+100]) for i in range(0,1501,100)])
        proof=dict(independently_qualified_cases=n,first_responses_observed=n,remaining_cases=1501-n,
            native_correct_candidate_incorrect=[],full_quality_qualified=n==1501,qualified_original_correct_cases=1458 if n==1501 else max(0,n-1),
            next_unqualified_case=dict(cases[n]) if n<1501 else None)
        return proof,plan

    def test_exact_prefix_advances_across_group_and_dataset_boundaries(self):
        for n,expected in [(0,(0,0)),(181,(1,81)),(200,(2,0)),(1319,(13,19)),(1500,(15,0)),(1501,None)]:
            with self.subTest(n=n):self.assertEqual(selection(*self.fixture(n)),expected)

    def test_loss_unqualified_first_response_or_out_of_order_case_stops(self):
        for fault in ('loss','unqualified','order','missing'):
            proof,plan=self.fixture(181)
            if fault=='loss':proof['native_correct_candidate_incorrect']=[dict(dataset='gsm8k',index=0)]
            elif fault=='unqualified':proof['first_responses_observed']+=1
            elif fault=='order':proof['next_unqualified_case']['zero_based_dataset_index']-=1
            elif fault=='missing':proof['remaining_cases']-=1
            with self.subTest(fault=fault),self.assertRaises(ValueError):selection(proof,plan)

    def test_false_complete_without_all1458_obligations_is_rejected(self):
        proof,plan=self.fixture(1501);proof['qualified_original_correct_cases']=1457
        with self.assertRaises(ValueError):selection(proof,plan)

    def test_dispatcher_requires_fresh_timestamp_and_actual_process_arguments(self):
        now=datetime.datetime.now(datetime.timezone.utc)
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);process=root/'123';process.mkdir();cmd=process/'cmdline'
            state=dict(utc=now.isoformat(),daemon_pid=123);cmd.write_bytes(b'python\0/path/gpu_queue.py\0run\0')
            controller.verify_dispatcher(state,root,now)
            for fault in ('stale','reused','missing'):
                state['utc']=(now-datetime.timedelta(seconds=60 if fault=='stale' else 0)).isoformat()
                if fault=='reused':cmd.write_bytes(b'python\0unrelated.py\0')
                if fault=='missing':cmd.unlink()
                with self.subTest(fault=fault),self.assertRaises(ValueError):controller.verify_dispatcher(state,root,now)

    def run_coordinator(self,root,mode):
        prep=root/'prep';prep.mkdir()
        for name in ('prepare_cast_quality.py','audit_cast_quality.py','cast_quality_coverage.py'):(prep/name).write_text('# CPU fixture\n')
        proof,plan=self.fixture(181);complete,_=self.fixture(1501)
        (prep/'cast_full_quality_partition_CPU_v2.json').write_text(json.dumps(plan))
        label='adk-31b-cast-quality-shard02-offset000-20261018-v5'
        jobs=root/'benchmarks/results/training_perf/gpu_queue/jobs';jobs.mkdir(parents=True)
        if mode=='failed_audit':
            job=jobs/label;job.mkdir();(job/'receipt.json').write_text('{}')
        calls=[]
        def child(argv,**kwargs):
            calls.append(argv)
            if 'status' in argv:
                state=dict(paused=mode=='paused',sensing_error=None,orphaned_jobs=[],running=[],pending=[label] if mode=='pending' else [])
                return subprocess.CompletedProcess(argv,0,json.dumps(state),'')
            if any(str(p).endswith('audit_cast_quality.py') for p in argv):
                (prep/'cast_quality_shard02_offset000_closed_audit_v5.json').write_text(json.dumps(dict(completed_segment_no_loss_qualified=False,shard_no_loss_qualified=False)))
            return subprocess.CompletedProcess(argv,0,'{}','')
        with patch.object(controller,'ROOT',root),patch.object(controller,'HERE',prep),patch.object(controller,'PERF',root/'perf'),patch.object(controller,'RUNTIME',root),patch.object(controller,'coverage',side_effect=[proof,complete]),patch.object(controller.subprocess,'run',side_effect=child),patch.object(controller,'verify_dispatcher'),patch.object(controller.time,'sleep'),contextlib.redirect_stdout(io.StringIO()):
            if mode=='failed_audit':
                with self.assertRaisesRegex(ValueError,'failed independent qualification'):controller.run(root/'output',60)
            else:controller.run(root/'output',60)
        admissions=[c for c in calls if any(str(p).endswith('prepare_cast_quality.py') for p in c)]
        if mode=='idle':
            self.assertEqual(len(admissions),1);self.assertEqual(admissions[0][-7:],['--shard','1','--offset','81','--version','v5','--admit'])
        else:self.assertEqual(admissions,[])
        status=json.loads((root/'output/status.json').read_text())
        self.assertEqual(status['state'],'stopped_for_review' if mode=='failed_audit' else 'complete')

    def test_pending_owned_handle_is_waited_without_restart_or_duplicate_admission(self):
        with tempfile.TemporaryDirectory() as name:self.run_coordinator(Path(name),'pending')

    def test_shared_pause_prevents_new_admission(self):
        with tempfile.TemporaryDirectory() as name:self.run_coordinator(Path(name),'paused')

    def test_idle_queue_admits_only_the_exact_next_suffix(self):
        with tempfile.TemporaryDirectory() as name:self.run_coordinator(Path(name),'idle')

    def test_failed_independent_audit_stops_before_any_successor(self):
        with tempfile.TemporaryDirectory() as name:self.run_coordinator(Path(name),'failed_audit')


if __name__=='__main__':unittest.main()
