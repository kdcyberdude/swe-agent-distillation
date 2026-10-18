"""Guarded original scorer and exact-input CPU quality closure admissions."""
import argparse,datetime,hashlib,json,subprocess
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');O=R/'benchmarks/results/training_perf/small_sft70_20261016';Q=R/'benchmarks/results/training_perf/gpu_queue/jobs'
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(2**20):h.update(b)
 return h.hexdigest()
def success(label):
 j=read(Q/label/'receipt.json');assert j['exit_code']==0 and j['reason']=='completed' and not j['timed_out']
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,choices=(7,11),required=True);p.add_argument('--phase',choices=('score','close'),required=True);a=p.parse_args();seed=a.seed
matched=O/f'compressed_MLP_scratch_seed{seed}_matched17_closed_v1.json';assert read(matched)['passed']
matched_label=f'small-sft70-compressed-MLP-scratch-seed{seed}-matched-readout-CPU-20261018-v1';success(matched_label)
label=f'small-sft70-compressed-MLP-scratch-seed{seed}-quality17-20261018-v1'
if a.phase=='score':
 job=read(O/f'small-sft70-compressible-seed{seed}-quality17-20261017-v1.json')
 def replace(n):return n.replace(f'compressible-seed{seed}',f'compressed-MLP-scratch-seed{seed}').replace(f'compressible_seed{seed}',f'compressed_MLP_scratch_seed{seed}').replace(f'small-sft70-compressed-MLP-scratch-seed{seed}-candidate17-20261017',f'small-sft70-compressed-MLP-scratch-seed{seed}-candidate17-20261018')
 pins={replace(n):sha(Path(replace(n))) for n in job['source_sha256']}
 for n,h in job['source_sha256'].items():
  if n==replace(n):assert sha(Path(n))==h,n
 paths=[matched,Q/matched_label/'receipt.json',O/'compressed_MLP_scratch_bracket_closed_v1.json',Path(__file__)]
 pins.update({str(p):sha(p) for p in paths});job['source_sha256']=pins;job['label']=label;job['command']=[replace(n) for n in job['command']]
 job['decision']=json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),decision='Original common HFSDPA heldout matched17 NLL after passed all400state/6rank/cache/source/init/originalcaps producer closure. Same44examples23repos2850targets/10000repo-bootstrap/+.01upper95 margin. Original seed-matched nativecontrol17 endpoints reused, protected129excluded. Short bracketpassed, no sustained70claim.',bounds='Original200s2CPU2math16GiB singleGPU diagnostic scorer, boardcap19500MiB, alloriginalruntime/scorer/data/nativeendpoint pins retained. One32MBcandidate state source archive needed by unchanged scorer; no repeated training.'))
else:
 success(label);gpu=read(Q/label/'job.json');assert all(sha(Path(n))==h for n,h in gpu['source_sha256'].items())
 score=read(Q/label/'worker/quality.json')
 files=[Q/label/n for n in ('job.json','launch.json','receipt.json','worker/quality.json')]+[matched]+[Path(n) for n in gpu['source_sha256']]
 for endpoint in score['scores'].values():
  if 'state' in endpoint.get('provenance',{}):
   f=Path(endpoint['provenance']['state']);files += [f,f.with_suffix('.json')]
 manifest=O/f'compressed_MLP_scratch_seed{seed}_quality_inputs_v1.json'
 with manifest.open('x') as f:f.write(json.dumps(dict(seed=seed,phase='quality',files={str(p):sha(p) for p in files},scope='Every final scorer and endpoint input SHA verified before archived bootstrap recomputation; no repeated raw-state copies in CPU archive.'),indent=2)+'\n')
 paths=[R/'benchmarks/training_perf'/n for n in ('gpu_queue.py','small_sft_compressed_mlp_scratch_quality_readout.py')]+[O/'compressed_MLP_scratch_quality_close_v1.py',Path(__file__),manifest]
 pins={n:h for n,h in gpu['source_sha256'].items() if Path(n).suffix in ('.py','.so')};pins.update({str(p):sha(p) for p in paths})
 job=dict(label=f'small-sft70-compressed-MLP-scratch-seed{seed}-quality-readout-CPU-20261018-v1',kind='cpu',gpus=[],cpu_threads=2,worker_threads=2,max_ram_gib=16,timeout_seconds=120,command=[str(R/'benchmarks/.venv/bin/python'),str(R/'benchmarks/training_perf/small_sft_compressed_mlp_scratch_quality_readout.py'),'--seed',str(seed),'--phase','quality'],source_sha256=pins,decision=json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),decision='Recompute original10000repo-bootstrap from immutable archived statistics source; verify all44examples23repos2850targets/no-padding/originalHFSDPA/seed/17updates/initialidentity/state+metadata hashes/+.01upper95 margin/protected129 exclusion. Exactfinalinputs selfverified before closure, no duplicate model states.',bounds='CPU120s2CPU2math16GiB/noCUDA. Heldout teacherforcedNLL only; no convergence, repair or sustained70 claim.')))
p=O/(job['label']+'.json')
with p.open('x') as f:f.write(json.dumps(job,indent=2)+'\n')
subprocess.run([str(R/'benchmarks/.venv/bin/python'),str(R/'benchmarks/training_perf/gpu_queue.py'),'enqueue',str(p)],check=True)
