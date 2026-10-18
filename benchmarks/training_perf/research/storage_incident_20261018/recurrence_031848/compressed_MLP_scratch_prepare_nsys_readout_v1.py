"""Exact-input candidate timeline closure and unchanged vendor timeline reports."""
import datetime,hashlib,json,subprocess
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');O=R/'benchmarks/results/training_perf/small_sft70_20261016';Q=R/'benchmarks/results/training_perf/gpu_queue/jobs'
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(2**20):h.update(b)
 return h.hexdigest()
label='small-sft70-compressed-MLP-scratch-nsys-20261018-v1';receipt=read(Q/label/'receipt.json');assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
gpu=read(Q/label/'job.json');assert all(sha(Path(n))==h for n,h in gpu['source_sha256'].items())
folder=O/'compressed-MLP-scratch-nsys-v1'
files=[folder/n for n in ('result.json','trace.nsys-rep','trace.sqlite','nsys_result.json','nsys_invocation.json')]+[folder/f'rank{rank}.{suffix}' for rank in range(6) for suffix in ('json','runner-complete.json','allocator.json','int8-recipe.json','int8-forward-cache.json','unbind-inputs.json','compressed-attention.json','training-state.safetensors','NVTX-scopes.json')]+[O/n for n in ('pilot6_closed_v1.json','unbind-cli-help-v1/rank0.unbind-inputs.json','sparse-score-pilot6-v1/rank0.sparse-score.json','compressible-build-v1/result.json')]+[Q/label/n for n in ('job.json','launch.json','receipt.json')]
manifest=O/'compressed_MLP_scratch_nsys_inputs_v1.json'
with manifest.open('x') as f:f.write(json.dumps(dict(files={str(p):sha(p) for p in files},scope='All original trace/finalstate/receipt/nativeinputs selfverified, CPU archives omit raw trace and model states.'),indent=2)+'\n')
old=read(O/'small-sft70-compressible-current-nsys-readout-CPU-20261017-v1.json')
pins={n:h for n,h in old['source_sha256'].items() if Path(n).suffix in ('.py','.so') and Path(n).name!='small_sft_sm120_heads.py'}
pins.update(gpu['source_sha256']);assert all(sha(Path(n))==h for n,h in pins.items())
paths=[R/'benchmarks/training_perf/small_sft_compressed_mlp_scratch_nsys_stats.py',O/'compressed_MLP_scratch_nsys_integrity_close_v1.py',Path(__file__),manifest];pins.update({str(p):sha(p) for p in paths})
job=dict(kind='cpu',gpus=[],label='small-sft70-compressed-MLP-scratch-nsys-readout-CPU-20261018-v1',cpu_threads=4,worker_threads=4,max_ram_gib=16,timeout_seconds=180,command=[str(R/'benchmarks/.venv/bin/python'),str(R/'benchmarks/training_perf/small_sft_compressed_mlp_scratch_nsys_stats.py'),'--profile',str(folder),'--output','/alex/gemma_swe_artifacts/small_sft70_20261016/compressed-MLP-scratch-nsys-stats-v1'],source_sha256=pins,decision=json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),decision='Close diagnostic genuineupdate exactwork/all400finitebyteequalreplicas/all6/originalcache+PLE+schedule+23-30GiBcombined+8compressedstores+120MLPcalls+40*(tokens+/-12288)rows/zeroerrors+restoredhooks. Then original4vendorNSYSreports on analysiscopy plus unchanged launchcorrelation/windowunion/geometry parser. Allrawinputhashes selfverified, rawmodels+trace not duplicated into sourcearchives.',bounds='CPU180s4CPU4math16GiB/noCUDA, vendorreportchild90s, analysiscopy retained. Diagnostic only, no MFU or cross-device causal inference.')))
p=O/(job['label']+'.json')
with p.open('x') as f:f.write(json.dumps(job,indent=2)+'\n')
subprocess.run([str(R/'benchmarks/.venv/bin/python'),str(R/'benchmarks/training_perf/gpu_queue.py'),'enqueue',str(p)],check=True)
