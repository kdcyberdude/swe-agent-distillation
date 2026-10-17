"""Synthetic parser fixtures only; never retained as actual GPU trace evidence."""
import csv,hashlib,json,struct,tempfile
from pathlib import Path
import unittest
from audit import audit_trace,canonical_graph,validate_graph,closed_audit

def var(n):
    out=b''
    while n>=128:out+=bytes([(n&127)|128]);n>>=7
    return out+bytes([n])
def field(n,value):return var((n<<3)|(2 if isinstance(value,bytes) else 0))+(var(len(value))+value if isinstance(value,bytes) else var(value))
def fixture(root):
    stem=root/'fixture_only';names={120:'TASK_LINEAR',204:'TASK_SCHD_PREPARE_BATCH'};blocks=5;values=[blocks|(1<<32)]+[0]*(blocks*4);rows=[]
    for block,typ,start in [(0,120,100),(4,204,90)]:
        for slot,kind,ts in [(0,0,start),(1,1,start+10)]:values[1+block+slot*blocks]=((ts<<32)|(block<<11)|(typ<<2)|kind)
        rows.append((typ,names[typ],block,0,0,start,start+10,10))
    raw=b''.join(struct.pack('<Q',v) for v in values);Path(str(stem)+'.profiler.bin').write_bytes(raw)
    factory={'num_workers':4,'num_local_schedulers':4,'num_remote_schedulers':0,'profiler_events_per_block':2}
    meta={**factory,'raw_sha256':hashlib.sha256(raw).hexdigest(),'dtype':'uint64','byte_order':'little','shape':[len(values)],'buffer_entries':len(values),'header_word':values[0],'num_groups':1,'tracepath':str(stem),'launch_started_monotonic_ns':10,'launch_completed_monotonic_ns':1000000,'timestamp_wrap_bound_passed':True,'wrap_bound_ns':2**32}
    Path(str(stem)+'.profiler.json').write_text(json.dumps(meta))
    with Path(str(stem)+'.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['task_type_id','task_type_name','block_idx','group_idx','event_no','begin_ts','end_ts','duration_ns']);w.writerows(rows)
    packets=b''
    for typ,name,block,g,no,start,end,duration in rows:
        for kind,ts in [(1,start),(2,end)]:
            event=field(9,kind)+field(11,block+1)
            if kind==1:event+=field(23,(name+'_0').encode())
            packets+=field(1,field(8,ts)+field(11,event))
    Path(str(stem)+'.perfetto-trace').write_bytes(packets)
    return stem,factory,names
class Audit(unittest.TestCase):
    def test_fixture_decoder_and_csv_perfetto_agree(self):
        with tempfile.TemporaryDirectory() as d:
            stem,factory,names=fixture(Path(d));r=audit_trace(stem,factory,{120:1},names)
            self.assertTrue(r['passed']);self.assertEqual(r['task_counts'],{120:1})
    def test_rejects_incomplete_full_model_counts(self):
        with tempfile.TemporaryDirectory() as d:
            stem,factory,names=fixture(Path(d))
            with self.assertRaisesRegex(ValueError,'lacks/duplicates'):audit_trace(stem,factory,{120:2},names)
    def test_rejects_header_collision_and_wrap_ambiguity(self):
        for field,value,reason in [('header_word',0,'header'),('timestamp_wrap_bound_passed',False,'wrap bound')]:
            with tempfile.TemporaryDirectory() as d:
                stem,factory,names=fixture(Path(d));p=Path(str(stem)+'.profiler.json');meta=json.loads(p.read_text());meta[field]=value;p.write_text(json.dumps(meta))
                with self.assertRaisesRegex(ValueError,reason):audit_trace(stem,factory,{120:1},names)
    def test_refuses_unclosed_worker_before_reading_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'receipt.json';p.write_text('{}')
            with self.assertRaisesRegex(ValueError,'not closed'):closed_audit(Path(d)/'missing',Path(d)/'missing_spec','',p)
    def test_graph_canonicalization_preserves_alias_and_dependency(self):
        task={'task_type':0,'inputs':[{'base_ptr':'x'}],'outputs':[{'base_ptr':'x'}],'trigger_event':2,'dependent_event':1}
        graph={'all_tasks':[task],'all_events':[],'first_tasks':[0]};renamed=json.loads(json.dumps(graph));renamed['all_tasks'][0]['inputs'][0]['base_ptr']='other';renamed['all_tasks'][0]['outputs'][0]['base_ptr']='other'
        self.assertEqual(canonical_graph(graph),canonical_graph(renamed))
        renamed['all_tasks'][0]['outputs'][0]['base_ptr']='different';self.assertNotEqual(canonical_graph(graph),canonical_graph(renamed))
        renamed=json.loads(json.dumps(graph));renamed['all_tasks'][0]['dependent_event']=0;self.assertNotEqual(canonical_graph(graph),canonical_graph(renamed))
if __name__=='__main__':unittest.main()
