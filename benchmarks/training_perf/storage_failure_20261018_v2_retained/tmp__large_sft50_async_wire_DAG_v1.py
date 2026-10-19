import collections,hashlib,json,os,sys
from pathlib import Path
from datetime import datetime,timezone
os.sched_setaffinity(0,{31});root=Path('/home/kd/Desktop/proj/gemma_swe');sys.path.insert(0,str(root))
art=root/'benchmarks/results/training_perf/large_sft_mfu40_20261015';q=root/'benchmarks/results/training_perf/gpu_queue/jobs'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
wirepath=art/'overlap_wire_programs_CPU_v1.json';compiled=read(wirepath)['records'][1]['compiled'];assert compiled['gpus']==[2,0,3,1,4,5]
labels=dict(native_cache31='large-sft50-single-bf16-high-PDS-cached31-pilot2-20261017-v1',selected_cache31='large-sft50-high-BF16-VJP-pilot2-20261018-v1',native_overlap27='large-sft50-receive-ahead-fullmodel-pilot2-20261017-v3')

def model(weights,slots,directional,GBps):
 cost={};edges=collections.defaultdict(set);meta={}
 def node(key,seconds=0,**info):
  if key not in cost:cost[key]=seconds;meta[key]=info
  else:assert cost[key]==seconds
  return key
 def edge(a,b):
  if a!=b:edges[a].add(b)
 for number,wire in enumerate(compiled['messages']):
  node(('wire',number),0 if GBps==0 else (wire['end']-wire['start'])*5376*2/(GBps*1e9),kind='wire',phase=wire['phase'])
 for stage,program in enumerate(compiled['programs']):
  rank=compiled['gpus'][stage];previous=node(('begin',stage));inputs={};ready={};pending={};nccl={};output_index=0
  for index,row in enumerate(program):
   kind=row['kind']
   if kind in ('send','recv'):
    message=row['message'];wire=compiled['messages'][message];current=('wire',message)
    key=(row['peer'],wire['phase']) if directional else row['peer']
    edge(previous,current)
    if key in nccl:edge(nccl[key],current)
    nccl[key]=current
    if kind=='recv':
     assert row['slot'] not in inputs;inputs[row['slot']]=message
    else:
     slot=ready.pop(tuple(wire['producer']));assert slot not in pending
     pending[slot]=current
   else:
    assert kind=='compute';phase='forward' if row['phase']=='F' else 'backward';doc,start=row['document'],row['start']
    current=node(('compute',stage,index),weights[rank,doc,phase,start],kind='compute',rank=rank,phase=phase,document=doc,start=start)
    edge(previous,current)
    if row['input_slot'] is not None:
     message=inputs.pop(row['input_slot']);assert message==row['input_message'];edge(('wire',message),current)
    previous=current
    if row['output_slot'] is not None:
     slot=output_index if slots==0 else output_index%slots;output_index+=1
     write=node(('output_copy',stage,index),kind='output_copy',rank=rank);edge(current,write)
     if slot in pending:edge(pending.pop(slot),write)
     previous=write;ready[tuple(row['task'])]=slot
  assert not inputs and not ready
  finish=node(('finish',stage));edge(previous,finish)
  for request in pending.values():edge(request,finish)
 indegree={key:0 for key in cost}
 for first,children in edges.items():
  for child in children:assert child in cost;indegree[child]+=1
 frontier=collections.deque(key for key,n in indegree.items() if n==0);stop={key:cost[key] for key in frontier};parent={}
 while frontier:
  first=frontier.popleft()
  for child in edges[first]:
   proposed=stop[first]+cost[child]
   if child not in stop or proposed>stop[child]:stop[child]=proposed;parent[child]=first
   indegree[child]-=1
   if indegree[child]==0:frontier.append(child)
 if len(stop)!=len(cost):return dict(acyclic=False,completed_nodes=len(stop),nodes=len(cost),scope='This dependency approximation cannot model the admitted live transport without cycles; no prediction admitted.')
 last=max(stop,key=stop.get);seconds=stop[last];critical=collections.defaultdict(float)
 while True:
  critical[(meta[last].get('rank'),meta[last].get('kind'))]+=cost[last]
  if last not in parent:break
  last=parent[last]
 assert abs(sum(critical.values())-seconds)<1e-8
 return dict(acyclic=True,conditional_seconds=seconds,nodes=len(cost),edges=sum(map(len,edges.values())),critical_seconds=[dict(rank=k[0],kind=k[1],seconds=v) for k,v in critical.items() if v])
records=[]
for cohort,label in labels.items():
 job=q/label;assert read(job/'receipt.json')['exit_code']==0
 ranks=[read(job/f'worker/rank{rank}.result.json') for rank in range(6)]
 for rep in (1,2):
  w={}
  for rank,r in enumerate(ranks):
   for row in r['stage_service_profiles'][rep]['samples']:
    if row['phase'] in ('forward','backward'):w[rank,row['document'],row['phase'],row['start']]=row['CUDA_stream_span_seconds']
  assert len(w)==2304
  cases=[]
  for slots in (1,2,4,0):
   for directional in (False,True):
    for GBps in (0,20):cases.append(dict(output_slots=slots or 'unlimited',directional_peer_streams=directional,ideal_bandwidth_GB_s=GBps,**model(w,slots,directional,GBps)))
  records.append(dict(cohort=cohort,repetition=rep,job=ref(job/'job.json'),cases=cases))
source=art/'research_sources/large_sft50_async_wire_DAG_v1.py';source.write_bytes(Path(__file__).read_bytes());out=art/'actual_overlap_async_wire_dependency_projection_v1.json'
r=dict(utc=datetime.now(timezone.utc).isoformat(),source=ref(source),compiled_wire=ref(wirepath),runtime=ref(root/'benchmarks/training_perf/large_sft_overlap_wire_runtime.py'),records=records,
 scope='Fixed actual receive-ahead CPU command order with current-stream capture at eachNCCLcall, peer-stream request order, input waits and output-slot-reuse waits aftercompute. Wire completion is a joint rendezvous with zero or ideal20GB/s cost; output copies zero. Directional is a hypothetical separate F/B peer stream. CUDAstream implementation assumptions are explicit, not proven by thisCPU model. Captured packet spans can already contain waits and change underdifferent lifetimes, so projections can doublecount and are not hardwarebounds or measuredgain. Original host/KV compute order retained; no new wire/runtime/memory/quality admission.',actual_SFT_FLOPs_credited=0,MFU_qualified=False)
with out.open('x') as f:f.write(json.dumps(r,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(readout=ref(out),zero_wire_shared_peer=[dict(cohort=r['cohort'],rep=r['repetition'],cases=[c for c in r['cases'] if not c['directional_peer_streams'] and c['ideal_bandwidth_GB_s']==0]) for r in records])))
