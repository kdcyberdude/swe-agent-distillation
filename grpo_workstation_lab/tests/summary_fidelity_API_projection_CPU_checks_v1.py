"""Actual source regression and focused projection immutability/identity checks."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
LAB=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LAB/'adapters'))
import summary_fidelity_API_projection_v1 as helper
PREPARE=helper.installed_prepare()

class Projection(unittest.TestCase):
    def test_actual_episode2_source_and_actual_API_messages(self):
        run=LAB/'experiments/LONG32KSUMMARYEPISODE2/base/attempt_01_seed_2026100302'
        raw=json.loads((run/'trajectory.json').read_text())['messages']
        rows=[json.loads(x) for x in (run/'context_requests.jsonl').read_text().splitlines() if x]
        record=next(x for x in rows if x.get('request_kind')=='summary_chunk')
        a,b=record['source_begin'],record['source_end']
        self.assertEqual(helper.sha(helper.indexed(raw[a:b],a).encode()),record['source_sha256'])
        visible,identity=helper.project(PREPARE,raw)
        self.assertEqual(len(visible),len(raw));self.assertLess(len(helper.indexed(visible[a:b],a)),200000)
        before=[x for x in rows if x.get('request_kind')=='agent'][-1]
        self.assertEqual(visible[:before['full_message_count']],before['messages'])
        self.assertEqual(visible[:2],before['messages'][:2])
    def test_no_raw_mutation_failure_evidence_and_direct_bound_call(self):
        raw=[{'role':'assistant','content':None,'reasoning_content':'internal',
            'tool_calls':[{'id':'a','function':{'name':'bash','arguments':'{"command":"pytest tests/x.py"}'}}],
            'extra':{'raw_output':'internal_capture'}},
            {'role':'tool','content':'<returncode>124</returncode>timeout traceback failed tests',
                'tool_call_id':'a','extra':{'returncode':124}}]
        saved=copy.deepcopy(raw);visible,_=helper.project(PREPARE,raw)
        self.assertEqual(raw,saved);self.assertEqual(visible,PREPARE(copy.deepcopy(raw)))
        self.assertEqual(visible[0]['tool_calls'],raw[0]['tool_calls'])
        self.assertEqual(visible[1]['content'],raw[1]['content']);self.assertNotIn('extra',visible[1])
        self.assertNotIn('reasoning_content',visible[0])
    def test_raw_to_projected_record_before_unchanged_incremental(self):
        full=[{'role':'system','content':'s'},{'role':'user','content':'task'},
            {'role':'tool','content':'<returncode>1</returncode>failure','extra':{'raw_output':'large'}}]
        saved=copy.deepcopy(full);calls=[]
        manager=SimpleNamespace(prepare_messages=PREPARE,_log=lambda name,value:calls.append(('record',name,value)))
        def original(self,projected,entries,**kwargs):calls.append(('original',projected,entries,kwargs));return 'same'
        self.assertEqual(helper.projected_incremental(original,manager,full,full[2:],source_begin=2,source_end=3),'same')
        self.assertEqual(full,saved);self.assertEqual([x[0] for x in calls],['record','original'])
        receipt=calls[0][2];self.assertEqual(receipt['raw_original_indexed_source_sha256'],helper.sha(helper.indexed(full[2:],2).encode()))
        self.assertEqual(receipt['projected_source_sha256'],helper.sha(helper.indexed(calls[1][2],2).encode()))
        self.assertEqual([x['source_message_index'] for x in receipt['per_message_mapping']],[0,1,2])
        with self.assertRaises(ValueError):helper.project(lambda x:x,full)

if __name__=='__main__':unittest.main()
