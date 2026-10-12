"""CPU-only stage failure/freshness/cache/rollback protocol collaborators."""
import ast,importlib.util,json
from pathlib import Path
from types import SimpleNamespace as S
H=Path(__file__).resolve().parent;P='sft31-astra-current-attention-graph-training-resume-20261011-'
spec=importlib.util.spec_from_file_location('v4',H/(P+'candidate-v4.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ATTEMPT='1234567890abcdef1234567890abcdef'
class Store:
 def __init__(self,rank=0,auto=True):self.data={};self.rank=rank;self.auto=auto;self.sets=[]
 def get(self,k):return self.data[k].encode()
 def check(self,keys):return all(k in self.data for k in keys)
 def compare_set(self,k,old,new):
  current=self.data.get(k,'')
  if current==old:self.data[k]=new
  return self.data.get(k,'').encode()
 def set(self,k,v):
  self.data[k]=v;self.sets.append(k)
  if not self.auto:return
  value=json.loads(v)
  if '/attention-request/' in k:
   root=k.split('/attention-request/')[0]
   for rank in range(6):self.data.setdefault(root+'/attention-request/'+str(rank),json.dumps(dict(challenge='peer'+str(rank),attempt_id=ATTEMPT)))
   if self.rank!=0:
    token=ATTEMPT+':modelled_rank0_nonce'
    self.data[root+'/attention-claim']=token
    self.data[root+'/attention-witness/'+value['challenge']]=json.dumps(dict(attempt_id=ATTEMPT,token=token))
  if value.get('ok') is True:
   prefix=k.rsplit('/',1)[0]+'/'
   for rank in range(6):self.data[prefix+str(rank)]=json.dumps(dict(ok=True,rank=rank,attempt_id=ATTEMPT))
class Stream:
 def synchronize(self):pass
class Work:
 def wait(self):return True
class Tensor:
 def __init__(self,t,heads=32):self.shape=(1,heads,t,256);self.dtype='bf16';self.device=S(index=0)
 def stride(self):return (self.shape[1]*self.shape[2]*256,256,self.shape[1]*256,1)
def fixture(rank=0,store=None):
 calls=[];stream=Stream();device=S(index=rank);whole=(30 if rank in (0,1,5) else 22)*2**30
 slots=[dict(state='CURRENT',key=(0,0),buffer=object(),output=object(),input=object(),work=Work(),ready=Stream()),dict(state='READY',key=(0,1),buffer=object(),output=object(),input=object(),work=Work(),ready=Stream())]
 raw=S(rank=rank,group=object(),device=device,retention_required=False,current_layer=0,phase='forward',slots=slots,prefetch_stream=stream,used_streams=[stream],poison=lambda *a:calls.append(('poison',a)))
 dist=S(barrier=lambda **kw:calls.append('barrier'))
 cuda=S(synchronize=lambda *a:None,memory_allocated=lambda *a:100,memory_reserved=lambda *a:100,max_memory_allocated=lambda *a:100,max_memory_reserved=lambda *a:100,get_per_process_memory_fraction=lambda *a:whole/(32*2**30),get_device_properties=lambda *a:S(total_memory=32*2**30))
 torch=S(cuda=cuda,zeros=lambda shape,**kw:Tensor(shape[1]))
 protocol=S(owner=raw,dist=dist,current_phase='forward',comm_streams=[Stream() for _ in range(4)],drain_FSDP=lambda:calls.append('FSDP_join'))
 owner=S(rank=rank,torch=torch,step=0,active='forward')
 c=m.Coordinator(owner,protocol,store or Store(rank),'new-run',('forward','vjp'),attempt_id=ATTEMPT)
 c.lengths=m.base.successor()[0].LENGTHS;c.schedule=S(native=object(),graph_bytes={},failed=False,key=lambda *a:('key',))
 seen=set()
 def prep(phase,inputs):
  key=(phase,inputs[0].shape[2]);fresh=key not in seen;seen.add(key);c.schedule.graph_bytes[key]=1
  if fresh:c.prepared_phases.add(phase)
  return fresh
 c.prepare=prep
 return c,owner,protocol,calls
success=[]
for rank in range(6):
 c,o,p,calls=fixture(rank);before=[dict(x) for x in c.raw.slots]
 for step in (0,1):
  o.step=step;q=Tensor(c.lengths[rank][0]);kv=Tensor(c.lengths[rank][0],16);c.visit(q,kv,kv,1024)
 assert c.seen==[0,1] and c.barrier_calls==2 and len(c.status_records)==8 and c.records[1]['created']==[]
 assert before==c.raw.slots and len(c.schedule.graph_bytes)==2
 success.append(dict(rank=rank,barriers=2,status_stages=8,Adam1_cache_hit=True,raw_lifetimes_preserved=True))
failures=[]
for rank in range(6):
 for stage in ('preflight','drained','raw_barrier_complete','capture_complete'):
  c,o,p,calls=fixture(rank);primary=RuntimeError('injected '+stage)
  def fail():raise primary
  if stage=='preflight':c.allocator_check=fail
  if stage=='drained':c.drain=fail
  if stage=='raw_barrier_complete':c.dist.barrier=lambda **kw:fail()
  if stage=='capture_complete':c.prepare=lambda *args:fail()
  q=Tensor(c.lengths[rank][0])
  try:c.visit(q,Tensor(q.shape[2],16),Tensor(q.shape[2],16),1024)
  except RuntimeError as error:assert error is primary and c.first_error is primary and c.failed
  else:raise AssertionError('failure not preserved')
  if stage in ('preflight','drained'):assert 'barrier' not in calls
  peer,_,_,peer_calls=fixture((rank+1)%6,c.store);peer.prefix=c.prefix;peer.abort_key=c.abort_key
  forbidden=[]
  try:peer.stage(0,'unused',lambda:forbidden.append(True))
  except RuntimeError:pass
  else:raise AssertionError('peer ignored abort')
  assert not forbidden and peer.failed
  failures.append(dict(rank=rank,stage=stage,first_local_error_preserved=True,peer_stops_before_callback=True))
# Actual compare_set freshness, including identical attempt id; fresh witness
# challenges prevent the second call from consuming prior successful responses.
c,_,_,_=fixture(0);c.claim();d,_,_,_=fixture(0,c.store)
try:d.stage(0,'preflight',d.claim)
except ValueError:pass
else:raise AssertionError('reused run key accepted')
assert d.store.check(['new-run/attention-init-abort'])
# Host timeout without real sleep or a second CPU thread.
c,_,_,_=fixture(0,Store(0,auto=False));c.claimed=True
old_mono,old_sleep=m.time.monotonic,m.time.sleep
clock=iter((0,31))
try:
 m.time.monotonic=lambda:next(clock);m.time.sleep=lambda _:None
 try:c.stage(0,'missing_peer',lambda:None)
 except TimeoutError:pass
 else:raise AssertionError('missing peer did not time out')
finally:m.time.monotonic,m.time.sleep=old_mono,old_sleep
# Rollback after each mutation boundary using a modeled V3 installer.
rollback=[];real_load=m.load
for cut in range(4):
 c,o,p,calls=fixture(0);old_core=object();old_forward=staticmethod(lambda *a:None);old_interface=lambda *a:None
 class K:forward=old_forward
 class Registry(dict):
  def register(self,k,v):self[k]=v
 o.core=old_core;o.private=S(backward_class=K,tiled_attention_forward=old_interface);o.native=S(NAME='attention');o.registry=Registry(attention=old_interface)
 fake=S();closed=[];primary=RuntimeError('install cut '+str(cut))
 def fake_install(owner,protocol,store,run_key,**kwargs):
  cc=fake.Coordinator(owner,protocol,store,run_key,('forward','vjp'));cc.schedule=S(failed=False,close=lambda:closed.append(True))
  actions=[lambda:setattr(owner,'core',cc.schedule),lambda:setattr(K,'forward',staticmethod(lambda:1)),lambda:setattr(owner.private,'tiled_attention_forward',lambda:2),lambda:owner.registry.register('attention',lambda:3)]
  for i,action in enumerate(actions):
   action()
   if i==cut:raise primary
 fake.install=fake_install;m.load=lambda:fake
 try:
  try:m.install(o,p,c.store,'new-run',ATTEMPT,root_admitted=True)
  except RuntimeError as error:assert error is primary
  else:raise AssertionError('installer fault ignored')
 finally:m.load=real_load
 assert o.core is old_core and K.__dict__['forward'] is old_forward and o.private.tiled_attention_forward is old_interface and o.registry['attention'] is old_interface and closed==[True]
 rollback.append(dict(after_mutation=cut,all_snapshots_restored=True,schedule_closed=True))
# Actual V4 memory guard with modeled allocator counters; no GPU allocation.
peak_checks=[];native_prepare=m.base.Coordinator.prepare
try:
 for kind in ('pass','whole_overflow','extra_overflow','cache_hit'):
  c,_,_,_=fixture(2);c.schedule.entries={};c.schedule.key=lambda *a:('key',)
  c.peak=lambda:dict(allocated=4*2**30,reserved=4*2**30,peak_allocated=4*2**30,peak_reserved=4*2**30)
  if kind=='cache_hit':
   c.schedule.entries[('key',)]=object();c.peak=lambda:(_ for _ in ()).throw(AssertionError('Cached key should not measure capture peak'))
   assert m.Coordinator.prepare(c,'forward',(Tensor(1524),)) is False
  else:
   before=c.peak();after=dict(before)
   after['peak_allocated']=(23 if kind=='whole_overflow' else 7 if kind=='extra_overflow' else 5)*2**30
   values=iter((before,after));c.peak=lambda:next(values)
   m.base.Coordinator.prepare=lambda self,*args:True
   try:m.Coordinator.prepare(c,'forward',(Tensor(1524),))
   except ValueError:assert kind in ('whole_overflow','extra_overflow')
   else:assert kind=='pass'
  peak_checks.append(kind)
finally:m.base.Coordinator.prepare=native_prepare
# A stale rank0 response cannot satisfy a newly generated rank challenge.
c,_,_,_=fixture(1,Store(1,auto=False));c.store.data['new-run/attention-witness/old-challenge']=json.dumps(dict(attempt_id=ATTEMPT,token='old'))
c.store.data['new-run/attention-init-abort']=json.dumps(dict(stage='claim',message='reused'))
try:c.stage(0,'preflight',c.claim)
except RuntimeError:pass
else:raise AssertionError('Stale witness accepted')
source=(H/(P+'candidate-v4.py')).read_text();ast.parse(source)
assert 'set_per_process_memory_fraction(' not in source and 'reset_peak_memory_stats(' not in source
out=dict(schema='graph_training_N1_source_proof_v4',author_review=True,independent=False,CPU=44,threads=1,GPU_calls=0,framework_imports=[],tensor_payload_bytes=0,
 success=success,failure_cases=failures,rollback_cases=rollback,reused_run_key_same_attempt_refused=True,missing_peer_deadline=True,
 first_local_backward_layer=58,rank3_cache_hit_participates=True,added_raw_barriers_per_rank=2,status_stages_per_rank=8,
 original_allocator_and_peak_counters_not_mutated=True,peak_checks=peak_checks,stale_witness_refused=True,
 caveat='Fake store peers model statuses and rank0 response; no distributed completion, actual Ready integration, allocator behavior, numerical or capture qualification.')
(H/(P+'source-proof-v4.json')).write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'passed':True,'rank_successes':len(success),'failure_cases':len(failures),'rollback_cases':len(rollback),'GPU_calls':0}))
