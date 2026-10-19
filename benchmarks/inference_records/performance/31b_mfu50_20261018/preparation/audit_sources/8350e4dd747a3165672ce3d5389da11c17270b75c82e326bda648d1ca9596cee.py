from pathlib import Path
import json,hashlib
root=Path('/home/kd/Desktop/proj/gemma_swe');job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-MTP-natural-history-20261018-v3/worker';result={}
for phase in ('native_before','MTP','native_after'):
 run=Path(json.loads(Path('/paths.json').read_text())[phase]);regions={}
 for name in ('cache','tmp'):
  base=run/name;rows=[]
  for p in sorted(base.rglob('*')):
   if not p.is_file() or p.suffix not in ('.py','.json'):continue
   data=p.read_bytes();row=dict(relative=str(p.relative_to(base)),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
   if p.suffix=='.py':row['normalized_sha256']=hashlib.sha256(data.replace(str(run).encode(),b'<RUN>')).hexdigest()
   else:
    try:
     value=json.loads(data);row['launch_metadata']={k:value[k] for k in ('name','num_warps','num_stages','num_ctas','shared','n_regs','n_spills') if isinstance(value,dict) and k in value}
    except (ValueError,UnicodeDecodeError):pass
   rows.append(row)
  regions[name]=rows
 result[phase]=regions
print(json.dumps(result))
