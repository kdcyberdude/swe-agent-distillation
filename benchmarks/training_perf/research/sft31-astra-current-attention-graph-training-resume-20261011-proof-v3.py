"""Single-thread CPU metadata/lifetime and exact-source checks; no frameworks."""
import ast,hashlib,importlib.util,json
from pathlib import Path
from types import SimpleNamespace as S
H=Path(__file__).resolve().parent;P='sft31-astra-current-attention-graph-training-resume-20261011-'
p=H/(P+'candidate-v3.py');spec=importlib.util.spec_from_file_location('v3',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
module,old,new=m.successor();assert 'with boundary(phase,key)' not in new
config=json.loads(m.CONFIG.read_text());types=config['text_config']['layer_types']
local=[i for i,t in enumerate(types) if t=='sliding_attention'];assert len(local)==50 and local[0]==0 and local[-1]==58 and types[59]=='full_attention'
base=H/'sft31-current-attention-centered-BF16-training-resume-20261010-installer-v1.py'
source=base.read_text();tree=ast.parse(source)
centered=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='Centered')
forward=next(n for n in centered.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
f=ast.get_source_segment(source,forward)
assert 'with owner.region("forward", window):\n                    return owner.core.forward(q,k,v,window)' in f
all_records=[]
for rank in range(6):
 events=[]
 class Stream:
  def synchronize(self):events.append('sync')
 class Work:
  def wait(self):events.append('wait');return True
 class Store:
  def set(self,key,value):events.append(('store_set',key))
  def wait(self,keys,timeout):assert len(keys)==6;events.append(('store_wait',tuple(keys)))
 class Tensor:
  def __init__(self,t):self.shape=(1,32,t,256);self.dtype='bf16';self.device=S(index=rank)
 stream=Stream();slots=[dict(state='CURRENT',key=(0,0),buffer=object(),output=object(),input=object(),work=Work(),ready=Stream()),dict(state='READY',key=(0,1),buffer=object(),output=object(),input=object(),work=Work(),ready=Stream())]
 raw=S(rank=rank,group=object(),device=S(index=rank),retention_required=False,current_layer=0,phase='forward',slots=slots,prefetch_stream=stream,used_streams=[stream],poison=lambda *a:events.append('poison'))
 dist=S(barrier=lambda **kw:events.append('barrier'))
 protocol=S(owner=raw,dist=dist,current_phase='forward',comm_streams=[Stream() for _ in range(4)],drain_FSDP=lambda:events.append('FSDP_join'))
 torch=S(cuda=S(synchronize=lambda *a:events.append('device_sync')),zeros=lambda shape,**kw:Tensor(shape[1]))
 owner=S(rank=rank,torch=torch,step=0,active='forward')
 c=m.Coordinator(owner,protocol,Store(),'unique-test-run',('forward','vjp'));c.lengths=module.LENGTHS
 c.schedule=S(native=object(),graph_bytes={},failed=False);seen=set()
 def prep(phase,inputs):
  key=(phase,inputs[0].shape[2]);fresh=key not in seen;seen.add(key);c.schedule.graph_bytes[key]=1
  events.append(('capture' if fresh else 'cached',phase,key[1]));return fresh
 c.prepare=prep
 lifetime=[(x['state'],x['key'],x['buffer'],x['output'],x['input'],x['work']) for x in slots]
 for step in range(7):
  owner.step=step;t=module.LENGTHS[rank][0 if step==0 else step-1];q=Tensor(t)
  c.visit(q,q,q,1024)
  protocol.current_phase='backward';raw.current_layer=58;c.visit(q,q,q,1024)
  protocol.current_phase='forward';raw.current_layer=0
 assert c.seen==list(range(7)) and c.barrier_calls==7 and c.raw_work_waits==14
 assert lifetime==[(x['state'],x['key'],x['buffer'],x['output'],x['input'],x['work']) for x in slots]
 assert len(seen)==(10 if rank==3 else 12)
 if rank==3:assert c.records[-1]['created']==[]
 # Each rank's boundary has raw barrier then completed-barrier host join,
 # capture/cache actions then completed-capture host join. No collective inside.
 blocks=[i for i,x in enumerate(events) if x=='barrier']
 for a,b in zip(blocks,blocks[1:]+[len(events)]):
  e=events[a:b];joins=[i for i,x in enumerate(e) if isinstance(x,tuple) and x[0]=='store_wait']
  ops=[i for i,x in enumerate(e) if isinstance(x,tuple) and x[0] in ('capture','cached')]
  assert len(joins)==2 and all(joins[0]<i<joins[1] for i in ops)
 all_records.append(dict(rank=rank,boundaries=c.seen,raw_barriers=c.barrier_calls,graph_keys=len(seen),created=[x['created'] for x in c.records]))
result=dict(schema='coordinated_training_graph_source_proof_v3',CPU=44,threads=1,GPU_calls=0,framework_imports=[],tensor_payload_bytes=0,
 actual_source_forward_inverse_anchor=True,actual_first_local_forward_layer=local[0],actual_first_local_backward_layer=local[-1],global_last_layer=59,
 all_rank_boundaries=all_records,every_rank_enters_even_cached=True,raw_slots_and_work_not_retired=True,
 new_collective_calls_per_rank=7,new_collective_scope='raw private group barrier, one per warm0/Adam1..6; no collective during graph-capture interval',
 native_NCCL_runtime_verified=False,actual_graph_fit=False,source_metadata_scope='Fake distributed/store operations verify call ordering and participation only; not actual communicator completion or graph capture.')
(H/(P+'source-proof-v3.json')).write_text(json.dumps(result,indent=2)+'\n')
prep=json.loads((H/(P+'preparation-v2.json')).read_text());prep.update(schema='held_coordinated_local_training_graph_v3',candidate=str(p),candidate_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),source_proof=result,
 first_blocking_dependency='Coordinated source protocol implemented; root operation result, exact runtime layout/autocast, raw/FSDP communicator protocol review and bounded actual private-pool fit remain required.',
 first_seen_policy='Every rank enters layer0 boundary during warm0 and Adam1..6 independently of graph-cache hit. Prepare eligible FW/VJP once there; native global and excluded phases. Host store gates prevent collective launches while a peer captures.',
 capture_fixture='Actual layer0 QKV; dummy contiguous zero BF16 gO only for VJP capture. Every productive VJP copies real incoming gO. No duplicate optimizer/model step or RNG consumption.',
 collective_ledger_delta=dict(per_rank_raw_barriers=7,per_rank_host_store_sets=14,per_rank_host_store_waits=14,original_gathers_and_grad_reductions_unchanged=True),
 timing='All boundary/drain/barrier/store/capture/memory-accounting time stays in original Owner call and productive interval for Adam1..6; warm0 time counted in whole job.')
prep['refs'][str(p)]=dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
prep['refs'][str(m.CONFIG)]=dict(bytes=m.CONFIG.stat().st_size,sha256=m.CONFIG_SHA)
(H/(P+'preparation-v3.json')).write_text(json.dumps(prep,indent=2)+'\n')
print(json.dumps({'passed':True,'all_ranks_boundaries':7,'first_local_backward':58,'GPU_calls':0}))
