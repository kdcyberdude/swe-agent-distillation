"""Original guard fixtures plus bounded observed-target-exit race regressions."""
import copy
import json
import os
from pathlib import Path
import resource
import time
import unittest
from unittest.mock import patch

import e2b_offpolicy_parent_session_resume_20261008_test as original_tests
import e2b_next_TRAIN20_parent_session_target_exit_resume_20261008_v1 as worker

original_tests.worker = worker


class TargetExitProof(original_tests.Proof):
    def reader_sequence(self,states):
        calls = []
        def identity(pid):
            if pid == 303:
                calls.append(pid)
                value = states[min(len(calls)-1,len(states)-1)]
                if value is None:raise ProcessLookupError(pid)
                return copy.deepcopy(value)
            return self.identity(pid)
        return identity,calls

    def test_observed_target_exits_between_initial_and_ancestry_read(self):
        identity,calls = self.reader_sequence([self.ids[303],None,None])
        with patch.object(worker,'process_identity',side_effect=identity):worker.bind_roles(self.parent,self.rows)
        self.assertNotIn((303,120),self.parent.pid_roles)
        events = [json.loads(s) for s in (self.parent.output/'cpu-partition-exited-targets.jsonl').read_text().splitlines()]
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]['initial_identity'],self.ids[303])
        self.assertEqual(events[0]['missing_ancestor'],303)
        self.assertTrue(events[0]['no_live_role_admitted'])
        self.assertEqual(len(calls),3)

    def test_target_exits_during_bounded_live_target_retry(self):
        identity,calls = self.reader_sequence([self.ids[303],None,self.ids[303],None,None])
        with patch.object(worker,'process_identity',side_effect=identity):worker.bind_roles(self.parent,self.rows)
        self.assertNotIn((303,120),self.parent.pid_roles)
        self.assertEqual(len(calls),5)

    def test_live_target_rechecked_with_unchanged_birth_and_ancestry(self):
        identity,calls = self.reader_sequence([self.ids[303],None,self.ids[303],self.ids[303]])
        with patch.object(worker,'process_identity',side_effect=identity):worker.bind_roles(self.parent,self.rows)
        self.assertEqual(self.parent.pid_roles[(303,120)],[12,13])
        self.assertFalse((self.parent.output/'cpu-partition-exited-targets.jsonl').exists())
        self.assertEqual(len(calls),4)

    def test_recycled_birth_cross_session_and_changed_parent_rejected_during_retry(self):
        for key,value in [('ticks',121),('sid',999),('uid',999),('ppid',999),('pgid',999)]:
            with self.subTest(key=key):
                identity,_ = self.reader_sequence([self.ids[303],None,{**self.ids[303],key:value}])
                with patch.object(worker,'process_identity',side_effect=identity),self.assertRaisesRegex(ValueError,'birth or ownership changed'):
                    worker.bind_roles(self.parent,self.rows)
                self.assertNotIn((303,120),self.parent.pid_roles)

    def test_stable_live_target_with_missing_ancestor_remains_rejected(self):
        self.ids.pop(202)
        with patch.object(worker,'process_identity',side_effect=self.identity),self.assertRaisesRegex(ValueError,'ancestry disappeared'):
            worker.bind_roles(self.parent,self.rows)
        self.assertNotIn((303,120),self.parent.pid_roles)

    def test_stable_unknown_live_session_is_not_skipped(self):
        self.ids[303]['sid'] = self.rows[303]['sid'] = 999
        with patch.object(worker,'process_identity',side_effect=self.identity),self.assertRaisesRegex(ValueError,'no recorded spawned session'):
            worker.bind_roles(self.parent,self.rows)
        self.assertNotIn((303,120),self.parent.pid_roles)


def main():
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    began = time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(128*2**20,128*2**20))
    result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(TargetExitProof))
    assert result.wasSuccessful()
    proof = dict(status='PROSPECTIVE_TARGET_EXIT_STRICT_GUARD_CPU_PASS',test_count=result.testsRun,
        original_session_guards_and_wrong_core_tests_reused=True,actual_episode_or_array_reads=0,
        worker_sha256=worker.sha(worker.__file__),test_source_sha256=worker.sha(__file__),
        frozen_original_sha256=worker.SOURCE_SHA,source_inverse_except_target_absence_retry=True,
        absent_target_is_skipped_without_live_role_admission=True,retry_bound=2,
        live_unknown_changed_birth_cross_session_wrong_core_rejected=True,
        signals_or_GPU_HTTP_Docker_framework_calls=0,actual_GPU_or_recipe_qualification=False,
        CPU=dict(affinity=[44],math_threads=1,AS_limit_bytes=128*2**20,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,seconds=time.monotonic()-began))
    assert proof['CPU']['peak_RSS_bytes'] <= 128*2**20 and proof['CPU']['seconds'] < 120
    output = Path(__file__).with_name('e2b-next-TRAIN20-target-exit-guard-CPU-proof-resume-20261008-v1.json')
    with output.open('x') as f:json.dump(proof,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    print(json.dumps(dict(proof=str(output),sha256=worker.sha(output),test_count=result.testsRun)))


if __name__ == '__main__':main()
