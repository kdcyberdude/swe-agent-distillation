"""Exact external graphics exception and dangerous ownership negatives only."""
import json
from pathlib import Path
import tempfile
import unittest

from e2b_owner_snapshot_v2 import check_owners,UUIDS,EXCLUDED_UUID,QUERY

HERE=Path(__file__).resolve().parent


class SessionGuard(unittest.TestCase):
    def run_guard(self,*,owner=None,identity=None,compute=None,exception=True,baseline_has_session=False,gpu=0):
        session=json.loads((HERE/'e2b_chat_fp32_attention_v3_graphics_session.json').read_text())['graphics_session']
        identity=identity or session;compute=compute or {'command':QUERY,'raw_stdout':f'{session["pid"]}, {EXCLUDED_UUID}, 20880\n',
            'raw_stderr':'','row_count':1,'rows':[{'pid':session['pid'],'uuid':EXCLUDED_UUID,'memory_mib':'20880'}],
            'wall_time_ns':1,'finished_wall_time_ns':2}
        owner=owner or {'pid':session['pid'],'type':'G','name':'python3'}
        baseline={'gpus':{0:{'owners':[owner] if baseline_has_session else []},2:{'owners':[]}}}
        snapshot={'gpus':{0:{'owners':[]},2:{'owners':[]}}};snapshot['gpus'][gpu]['owners']=[owner]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            result=check_owners(999,(0,2),baseline,path,graphics_exception=session if exception else None,
                sampler=lambda unused:snapshot,process_tree=lambda unused:{999:{'rss':0}},
                identity_reader=lambda unused:identity,compute_reader=lambda:compute)
            events=path/'graphics-session-checks.jsonl'
            return result,[] if not events.exists() else [json.loads(row) for row in events.read_text().splitlines()]

    def test_exact_session_graphics_allowed_and_evidence_retained(self):
        _,events=self.run_guard();self.assertEqual(len(events),1);self.assertTrue(events[0]['passed'])
        self.assertEqual(events[0]['compute_snapshot']['row_count'],1)

    def test_compute_changed_identity_unknown_pid_and_gpu2_reject(self):
        session=json.loads((HERE/'e2b_chat_fp32_attention_v3_graphics_session.json').read_text())['graphics_session']
        cases=[{'owner':{'pid':session['pid'],'type':kind,'name':'python3'}} for kind in ('C','C+G')]
        cases += [{'identity':{**session,'start_ticks':session['start_ticks']+1}},
            {'identity':{**session,'argv_sha256':'0'*64}}, {'owner':{'pid':session['pid']+1,'type':'G','name':'python3'}},
            {'gpu':2},{'exception':False}, {'compute':{'rows':[{'pid':session['pid'],'uuid':UUIDS[0]}]}},
            {'compute':{'rows':[{'pid':session['pid'],'uuid':EXCLUDED_UUID},{'pid':session['pid'],'uuid':UUIDS[2]}]}}]
        for case in cases:
            with self.subTest(case=case),self.assertRaises(ValueError):self.run_guard(**case)

    def test_session_baseline_does_not_bypass_current_compute_or_start_check(self):
        session=json.loads((HERE/'e2b_chat_fp32_attention_v3_graphics_session.json').read_text())['graphics_session']
        with self.assertRaises(ValueError):self.run_guard(baseline_has_session=True,identity={**session,'start_ticks':0})
        with self.assertRaises(ValueError):self.run_guard(baseline_has_session=True,compute={'rows':[]})


if __name__=='__main__':unittest.main()
