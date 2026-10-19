import ast,bisect,collections,hashlib,json,math,os,resource,signal,statistics,time
from pathlib import Path
from datetime import datetime,timezone
os.sched_setaffinity(0,{31});os.nice(10);signal.alarm(120);began=time.monotonic()
root=Path('/home/kd/Desktop/proj/gemma_swe');art=root/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
def read(p):return json.loads(p.read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
parser=art/'research_sources/large_sft50_overlap_trace_analysis_v1.py';tree=ast.parse(parser.read_text());nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('events','union')];scope=dict(json=json);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(parser)+':pure_functions','exec'),scope);parse,union=scope['events'],scope['union']
prior=read(art/'receive_ahead_GPU3_CUDA_trace_analysis_v1.json');trace=Path(prior['trace']['path']);assert trace.stat().st_size==prior['trace']['bytes'] and sha(trace)==prior['trace']['sha256']
key_ids={};keys=[];kernels=[];NCCL=[];copies=[]
with trace.open() as f:
 for x in parse(f):
  cat=x.get('cat');name=x.get('name','')
  if x.get('ph')!='X' or cat not in ('kernel','gpu_memcpy'):continue
  first=float(x['ts']);last=first+float(x['dur']);args=x.get('args',{})
  if cat=='gpu_memcpy':
   if 'HtoD' in name or 'DtoH' in name:copies.append((first,last))
   continue
  if 'nccl' in name.lower():NCCL.append((first,last));continue
  key=name,tuple(args['grid']),tuple(args['block'])
  if key not in key_ids:key_ids[key]=len(keys);keys.append(key)
  kernels.append((first,last,key_ids[key]))
NCCL=union(NCCL);copies=union(copies)
assert len(kernels)==prior['GPU_activity']['non_NCCL_kernels']['events']
def fraction(first,last,rows,ends):
 if last==first:return 0
 index=bisect.bisect_right(ends,first);overlap=0
 while index<len(rows) and rows[index][0]<last:
  a,b=rows[index];overlap+=max(0,min(last,b)-max(first,a));index+=1
 return overlap/(last-first)
endsN=[b for a,b in NCCL];endsC=[b for a,b in copies];groups=collections.defaultdict(lambda:collections.defaultdict(list));ambiguous=0;base=min(a for a,b,k in kernels)
for first,last,key in kernels:
 nf=fraction(first,last,NCCL,endsN);cf=fraction(first,last,copies,endsC)
 if .05<nf<.95 or .05<cf<.95:ambiguous+=1;continue
 state=('NCCL' if nf>=.95 else 'no_NCCL')+(' + copy' if cf>=.95 else ' + no_copy')
 groups[key][state].append((last-first)/1000)
rows=[]
for index,cells in groups.items():
 name,grid,block=keys[index];stats={}
 for state,values in cells.items():
  values.sort();trim=int(len(values)*.05);trimmed=values[trim:len(values)-trim] if trim else values
  stats[state]=dict(count=len(values),median_ms=statistics.median(values),trimmed_mean_ms=statistics.mean(trimmed),sum_seconds=sum(values)/1000)
 comparisons=[]
 for copy in (' + no_copy',' + copy'):
  cold=stats.get('no_NCCL'+copy);hot=stats.get('NCCL'+copy)
  if cold and hot and min(cold['count'],hot['count'])>=20:
   comparisons.append(dict(copy_present=copy==' + copy',NCCL_overlap_median_ratio=hot['median_ms']/cold['median_ms'],NCCL_overlap_trimmed_mean_ratio=hot['trimmed_mean_ms']/cold['trimmed_mean_ms']))
 total=sum(x['sum_seconds'] for x in stats.values())
 if total>=.1:rows.append(dict(name=name,grid=grid,block=block,total_classified_seconds=total,cells=stats,comparisons=comparisons))
rows.sort(key=lambda r:r['total_classified_seconds'],reverse=True)
source=art/'research_sources/large_sft50_kernel_contention_association_v1.py';source.write_bytes(Path(__file__).read_bytes());out=art/'receive_ahead_GPU3_kernel_contention_association_v1.json'
with out.open('x') as f:f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),source=ref(source),trace=prior['trace'],kernels_seen=len(kernels),ambiguous_partial_overlap_excluded=ambiguous,records=rows,
 scope='Observational same-kernel-name/grid/block duration strata in one instrumentedGPU3 update, conditioned on>=95% or<=5% NCCL andhost-copy overlap. Different model layers, tensorvalues, clocks, CPUenqueue history andmask geometry mayremain mixed; neither association norabsence establishes causality. No newGPU/model work, no counterfactual time saving or performance promotion.',actual_SFT_FLOPs_credited=0,causal_contention_proven=False,CPU_seconds=time.monotonic()-began,peak_CPU_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(readout=ref(out),kernels=len(kernels),ambiguous=ambiguous,largest=[dict(name=r['name'][:100],grid=r['grid'],seconds=r['total_classified_seconds'],counts={k:v['count'] for k,v in r['cells'].items()},comparisons=r['comparisons']) for r in rows[:9]],CPU_seconds=time.monotonic()-began)))
