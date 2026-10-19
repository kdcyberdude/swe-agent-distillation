import ast,collections,hashlib,io,json,math,os,resource,signal,time
from datetime import datetime,timezone
from pathlib import Path
os.sched_setaffinity(0,{31});os.nice(10);signal.alarm(120);began=time.monotonic()
root=Path('/home/kd/Desktop/proj/gemma_swe');art=root/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
def read(p):return json.loads(p.read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
original=art/'research_sources/large_sft50_overlap_trace_analysis_v1.py';tree=ast.parse(original.read_text());nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('events','union','duration','overlap')];assert len(nodes)==4
scope=dict(json=json);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(original)+':pure_parser_functions_only','exec'),scope)
parse,union,duration,overlap=[scope[x] for x in ('events','union','duration','overlap')]
prior=read(art/'receive_ahead_GPU3_CUDA_trace_analysis_v1.json');path=Path(prior['trace']['path']);assert path.stat().st_size==prior['trace']['bytes'] and sha(path)==prior['trace']['sha256']
intervals=collections.defaultdict(list);streams=collections.defaultdict(collections.Counter);annotations=collections.defaultdict(list);samples={};count=0
with path.open() as stream:
 for event in parse(stream):
  count+=1;cat=event.get('cat','');name=event.get('name','');args=event.get('args',{})
  if cat in ('user_annotation','gpu_user_annotation'):
   annotations[cat].append({k:event[k] for k in ('name','ph','ts','dur','pid','tid','args') if k in event})
  if cat in ('cuda_runtime','cuda_driver') and any(x in name for x in ('Synchronize','WaitEvent')) and name not in samples:samples[name]=event
  if event.get('ph')!='X' or cat not in ('kernel','gpu_memcpy','gpu_memset'):continue
  first=float(event['ts']);last=first+float(event['dur']);assert last>=first
  if cat=='kernel':kind='NCCL' if 'nccl' in name.lower() else 'compute'
  elif cat=='gpu_memset':kind='memset'
  elif 'HtoD' in name:kind='HtoD'
  elif 'DtoH' in name:kind='DtoH'
  else:kind='other_copy'
  intervals[kind].append((first,last));streams[kind][str(args.get('stream'))]+=1
assert count==prior['event_count']
merged={kind:union(rows) for kind,rows in intervals.items()};kinds=sorted(merged);edges=[]
for i,kind in enumerate(kinds):
 for first,last in merged[kind]:
  if last>first:edges.extend(((first,i,1),(last,i,-1)))
edges.sort();active=[0]*len(kinds);histogram=collections.defaultdict(float);previous=edges[0][0]
for at,index,delta in edges:
 if at>previous:histogram[tuple(kinds[i] for i,n in enumerate(active) if n)]+=(at-previous)/1e6
 active[index]+=delta;assert active[index]>=0;previous=at
assert not any(active)
span=(edges[-1][0]-edges[0][0])/1e6;assert abs(sum(histogram.values())-span)<1e-6
compute=merged['compute'];gaps=[(a[1],b[0]) for a,b in zip(compute,compute[1:]) if b[0]>a[1]]
no_compute=sum(v for ks,v in histogram.items() if 'compute' not in ks)
copy_idle=sum(v for ks,v in histogram.items() if 'compute' not in ks and any(k in ks for k in ('HtoD','DtoH','other_copy')))
nccl_idle=sum(v for ks,v in histogram.items() if 'compute' not in ks and 'NCCL' in ks)
source=art/'research_sources/large_sft50_trace_gap_partition_v1.py';source.write_bytes(Path(__file__).read_bytes())
out=art/'receive_ahead_GPU3_compute_gap_partition_v1.json'
report=dict(utc=datetime.now(timezone.utc).isoformat(),source=ref(source),original_parser=ref(original),trace=prior['trace'],event_count=count,stream_event_counts={k:dict(v) for k,v in streams.items()},
 complete_GPU_span_seconds=span,exact_activity_state_partition=[dict(active_categories=list(k),seconds=v) for k,v in sorted(histogram.items())],
 noncompute_seconds=no_compute,noncompute_intersect_any_copy_seconds=copy_idle,noncompute_intersect_NCCL_seconds=nccl_idle,
 compute_gap_count=len(gaps),compute_internal_gap_seconds=duration(gaps),longest_compute_gaps_us=sorted([b-a for a,b in gaps],reverse=True)[:30],
 annotation_counts={k:len(v) for k,v in annotations.items()},annotation_samples={k:v[:4] for k,v in annotations.items()},synchronization_API_samples=samples,
 scope='Exact activity interval partition of one retained instrumented native-overlap update onGPU3. Noncompute intervals overlapping copies bound only exposed copies in this observed timeline; overlapping copy/kernel contention, changed schedule and CPU gaps are separate. NCCL kernel duration includes remote waiting, not pure transfer. Event overlap is not counterfactual removable time. No original31-cache same-timeline control, no newGPU/model execution, no MFU/quality claim.',
 causal_contention_proven=False,actual_SFT_FLOPs_credited=0,CPU_seconds=time.monotonic()-began,peak_CPU_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
with out.open('x') as f:f.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(readout=ref(out),GPU_span=span,noncompute=no_compute,noncompute_copy=copy_idle,noncompute_NCCL=nccl_idle,states=report['exact_activity_state_partition'],annotation_samples=report['annotation_samples'],CPU_seconds=report['CPU_seconds'],RSS_GiB=report['peak_CPU_RSS_bytes']/2**30)))
