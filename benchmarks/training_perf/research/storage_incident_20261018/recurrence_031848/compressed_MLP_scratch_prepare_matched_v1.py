"""Once-only exact-input matched17 CPU closure; no extra model archives."""
import argparse,datetime,hashlib,json,subprocess
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');O=R/'benchmarks/results/training_perf/small_sft70_20261016';Q=R/'benchmarks/results/training_perf/gpu_queue/jobs'
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(2**20):h.update(b)
 return h.hexdigest()
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,choices=(7,11),required=True);seed=p.parse_args().seed
label=f'small-sft70-compressed-MLP-scratch-seed{seed}-candidate17-20261018-v1';receipt=read(Q/label/'receipt.json');assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
gpu=read(Q/label/'job.json');assert all(sha(Path(n))==h for n,h in gpu['source_sha256'].items())
folder=O/f'compressed-MLP-scratch-seed{seed}-candidate17-v1'
control='small-sft15-cache16-control17-20261013-v3' if seed==7 else 'small-sft15-seed11-control17-20261013-v1'
files=[folder/'result.json']+[folder/f'rank{rank}.{suffix}' for rank in range(6) for suffix in ('json','runner-complete.json','allocator.json','int8-recipe.json','int8-forward-cache.json','unbind-inputs.json','compressed-attention.json','training-state.safetensors')]
files += [Q/label/n for n in ('job.json','launch.json','receipt.json')]+[O/n for n in ('zero-control6-v1/result.json','compressible-build-v1/result.json','unbind-cli-help-v1/rank0.unbind-inputs.json','compressed_MLP_scratch_bracket_closed_v1.json')]+[R/'benchmarks/results/training_perf/small_sft15_20261013'/control/'result.json']
manifest=O/f'compressed_MLP_scratch_seed{seed}_matched_inputs_v1.json'
with manifest.open('x') as f:f.write(json.dumps(dict(phase='matched',seed=seed,files={str(p):sha(p) for p in files},scope='FinalSHA inputs selfverified before tensors/JSON; six raw model states remain only in producer cohort, no duplicated CPU archives.'),indent=2)+'\n')
paths=[R/'benchmarks/training_perf'/n for n in ('gpu_queue.py','small_sft_compressed_mlp_scratch_quality_readout.py','small_sft_sparse_score.py')]+[O/'compressed_MLP_scratch_matched_close_v1.py',Path(__file__),manifest]
pins=dict(gpu['source_sha256']);pins.update({str(p):sha(p) for p in paths})
job=dict(kind='cpu',gpus=[],label=f'small-sft70-compressed-MLP-scratch-seed{seed}-matched-readout-CPU-20261018-v1',cpu_threads=2,worker_threads=2,max_ram_gib=16,timeout_seconds=120,command=[str(R/'benchmarks/.venv/bin/python'),str(R/'benchmarks/training_perf/small_sft_compressed_mlp_scratch_quality_readout.py'),'--phase','matched','--seed',str(seed)],source_sha256=pins,decision=json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),decision='Close17realupdates/all400finitebyteequalreplicas/6ranks/originalusefulwork+objective+LoRA+initialadaptermatchednativecontrol/currentcache+schedule+PLE+nativekernels+original23-30GiBcombinedmemory+8compressedstores+1080MLPcalls+360*(tokens+/-12288)rows+zeroleaks/errors. ExactSHA inputs selfverified, CPU archives omit raw model states. Required before originalHFSDPA quality scorer.',bounds='CPU120s2CPU2math16GiB/noCUDA. Originalstrict17producercloser preserved with scoped new8store+MLP invariants, no accuracy/quality margin changes. Quality and sustained MFU separate.')))
p=O/(job['label']+'.json')
with p.open('x') as f:f.write(json.dumps(job,indent=2)+'\n')
subprocess.run([str(R/'benchmarks/.venv/bin/python'),str(R/'benchmarks/training_perf/gpu_queue.py'),'enqueue',str(p)],check=True)
