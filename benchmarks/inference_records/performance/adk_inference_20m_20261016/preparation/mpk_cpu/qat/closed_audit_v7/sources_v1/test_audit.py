"""Synthetic temporary format/lifecycle fixtures only; no GPU evidence claims."""
from pathlib import Path
from types import SimpleNamespace
import csv,hashlib,json,struct,subprocess,tempfile,unittest
import audit
import queued_audit as q

def var(n):
 out=b''
 while n>=128:out+=bytes([(n&127)|128]);n>>=7
 return out+bytes([n])
def field(n,value):return var((n<<3)|(2 if isinstance(value,bytes) else 0))+(var(len(value))+value if isinstance(value,bytes) else var(value))
def fixture(root):
 stem=root/'SYNTHETIC_ONLY';blocks=5;values=[blocks|(1<<32)]+[0]*(blocks*8);rows=[];names={10:'TASK_BEGIN_TASK_GRAPH',126:'TASK_GEMMA31B_ORIGINAL_QAT_TILE',204:'TASK_SCHD_PREPARE_BATCH'}
 for block,typ,event,start in [(0,10,0,100),(0,126,1,120),(1,126,0,110),(4,204,0,90)]:
  for kind,ts in [(0,start),(1,start+10)]:values[1+block+(2*event+kind)*blocks]=(ts<<32)|(event<<19)|(block<<11)|(typ<<2)|kind
  rows.append((typ,names[typ],block,0,event,start,start+10,10))
 raw=struct.pack('<'+'Q'*len(values),*values);Path(str(stem)+'.profiler.bin').write_bytes(raw)
 factory={'num_workers':4,'num_local_schedulers':4,'num_remote_schedulers':0,'profiler_events_per_block':4}
 meta={**factory,'raw_sha256':hashlib.sha256(raw).hexdigest(),'dtype':'uint64','byte_order':'little','shape':[len(values)],'buffer_entries':len(values),'header_word':values[0],'num_groups':1,'tracepath':str(stem),'launch_started_monotonic_ns':10,'launch_completed_monotonic_ns':1000000,'timestamp_wrap_bound_passed':True,'wrap_bound_ns':2**32};Path(str(stem)+'.profiler.json').write_text(json.dumps(meta))
 with Path(str(stem)+'.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['task_type_id','task_type_name','block_idx','group_idx','event_no','begin_ts','end_ts','duration_ns']);w.writerows(rows)
 packets=b''
 for typ,name,block,group,event,start,end,duration in rows:
  for kind,ts in [(1,start),(2,end)]:
   e=field(9,kind)+field(11,block+1)
   if kind==1:e+=field(23,(name+'_'+str(event)).encode())
   packets+=field(1,field(8,ts)+field(11,e))
 Path(str(stem)+'.perfetto-trace').write_bytes(packets);return stem,factory,names
class Audit(unittest.TestCase):
 def test_raw_CSV_Perfetto_exact_two_Task126(self):
  with tempfile.TemporaryDirectory() as d:
   stem,factory,names=fixture(Path(d));r=audit.parser().audit_trace(stem,factory,{0:1,10:1,126:2},names);self.assertTrue(r['passed']);self.assertEqual(r['task_counts'],{10:1,126:2})
 def test_rejects_capacity_header_wrap_and_missing_tile(self):
  for key,value in [('header_word',0),('timestamp_wrap_bound_passed',False),('buffer_entries',1)]:
   with tempfile.TemporaryDirectory() as d:
    stem,factory,names=fixture(Path(d));p=Path(str(stem)+'.profiler.json');meta=json.loads(p.read_text());meta[key]=value;p.write_text(json.dumps(meta))
    with self.assertRaises(ValueError):audit.parser().audit_trace(stem,factory,{0:1,10:1,126:2},names)
  with tempfile.TemporaryDirectory() as d:
   stem,factory,names=fixture(Path(d))
   with self.assertRaises(ValueError):audit.parser().audit_trace(stem,factory,{0:1,10:1,126:3},names)
 def test_actual_BF16_decode_and_FP64_recompute(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'SYNTHETIC_ONLY.bf16';p.write_bytes(struct.pack('<64H',*([0x3f80]*64)));values=audit.decode_bf16(p);self.assertEqual(values,[1.0]*64);self.assertTrue(audit.metrics(values,[1.0]*64)['passed']);self.assertFalse(audit.metrics(values,[2.0]*64)['passed'])
 def test_unclosed_parent_reads_no_worker(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'receipt.json';p.write_text('{}')
   with self.assertRaisesRegex(ValueError,'not closed'):audit.closed_audit(Path(d)/'MISSING_WORKER',Path(d)/'MISSING_SPEC','',p)
 def test_only_receipt_polled_and_420second_bound(self):
  t=[0.];reads=[];p=Path('/SYNTHETIC_PARENT_RECEIPT')
  def read(path):reads.append(path);return '{}'
  result=q.wait_for_terminal(p,timeout=2,interval=1,clock=lambda:t[0],sleep=lambda n:t.__setitem__(0,t[0]+n),read=read)
  self.assertFalse(result['terminal']);self.assertEqual(reads,[p]*3)
  with self.assertRaises(ValueError):q.wait_for_terminal(p,timeout=421)
 def test_closed_failed_parent_audited_and_retained_without_GPU(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);receipt=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/gpu_queue/jobs')/audit.LABEL/'receipt.json';args=SimpleNamespace(output_dir=root/'adapter',auditor=q.AUDITOR,auditor_sha256=q.AUDITOR_SHA,parent_receipt=receipt,parent_label=audit.LABEL,input_dir=root/'MISSING_WORKER',spec=root/'MISSING_SPEC',spec_sha256='SYNTHETIC_ONLY',wait_seconds=1,poll_interval=1,audit_seconds=120);calls=[]
   def execute(cmd,**kw):calls.append((cmd,kw));Path(cmd[-1]).write_text('{"operation_screen_passed":false}');return subprocess.CompletedProcess(cmd,1,'synthetic partial','')
   r=q.run(args,wait=lambda *a,**k:{'terminal':True,'receipt':{'label':audit.LABEL,'exit_code':1}},execute=execute)
   self.assertEqual(r,1);self.assertEqual(len(calls),1);self.assertEqual(calls[0][1]['env']['CUDA_VISIBLE_DEVICES'],'');self.assertNotIn('ADK_MPK_ADMITTED',calls[0][1]['env']);self.assertFalse(json.loads((args.output_dir/'completion.json').read_text())['GPU_successor'])
if __name__=='__main__':unittest.main()
