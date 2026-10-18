"""Admit native-add cost screen only after both caller-thread coverage passes."""
import datetime,hashlib,json,subprocess
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');O=R/'benchmarks/results/training_perf/small_sft70_20261016';Q=R/'benchmarks/results/training_perf/gpu_queue/jobs';H=R/'benchmarks/training_perf'
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(2**20):h.update(b)
 return h.hexdigest()
def completed(label):
 d=Q/label;r=read(d/'receipt.json');j=read(d/'job.json');l=read(d/'launch.json')
 assert r['exit_code']==0 and r['reason']=='completed' and not r['timed_out']
 assert sha(d/'job.json')==l['job_sha256'] and l['source_sha256']==j['source_sha256']
 assert all(sha(Path(n))==h and sha(d/'sources'/h)==h for n,h in j['source_sha256'].items())
 return j
cli_label='small-sft70-compressed-pool-add-CLI-CPU-20261018-v2';cli=completed(cli_label)
cli_result=O/'compressed-pool-add-CLI-CPU-v2/result.json';v=read(cli_result)
assert v['passed'] and len(v['commands'])==2 and all(c['exit_code']==0 for c in v['commands'])
paths=[Path(__file__),cli_result,Q/cli_label/'receipt.json',Q/cli_label/'job.json',O/'compressed_pool_capability_closed_v2.json']
rows=[]
for device,cap in [(0,[12,0]),(2,[8,9])]:
 label=f'small-sft70-compressed-pool-backward-GPU{device}-20261018-v1';job=completed(label)
 p=O/f'compressed-pool-backward-GPU{device}-v1/result.json';v=read(p)
 assert v['passed'] and v['physical_combined_upper_bytes']<=8*2**30
 assert v['GPU_UUID']==read(Q/label/'launch.json')['uuids'][0]
 assert read(O/f'compressed-pool-GPU{device}-v2/result.json')['capability']==cap
 caller=v['caller_thread'];callbacks=v['callbacks'];assert len(callbacks)==21
 assert all(r['in_pool'] and r['thread']==caller for r in callbacks[4:17])
 assert all(not r['in_pool'] for r in callbacks[:4]+callbacks[17:])
 assert len(v['checkpoint_forward_and_replay'])==2 and not v['checkpoint_forward_and_replay'][0]['in_pool'] and v['checkpoint_forward_and_replay'][1]['in_pool']
 assert v['checkpoint_forward_and_replay'][1]['thread']==caller
 assert all(v['final'][k]==0 for k in ['live_bytes','live_allocations','cleanup_errors','rejected_allocations','last_CUDA_status'])
 lib=O/'compressed-pool-CPU-v1/build/compressed_pool.so';assert sha(lib)==v['library_sha256']
 rows.append(dict(device=device,capability=cap,label=label,result_sha256=sha(p),final=v['final']))
 paths.extend([p,Q/label/'receipt.json',Q/label/'job.json'])
closed=O/'compressed_pool_backward_coverage_closed_v1.json'
with closed.open('x') as f:f.write(json.dumps(dict(passed=True,rows=rows,source_sha256={str(p):sha(p) for p in paths},scope='Three repeated caller-thread backwards include independent native engine sums, nonreentrant checkpoint replay, exception propagation/restoration and later normal worker backward. Toy only; no performance, NCCL or model claim.'),indent=2)+'\n')
paths.extend([closed,lib,O/'MLP-inputs/metadata.json',O/'MLP-inputs/12288.safetensors'])
metadata=read(O/'MLP-inputs/metadata.json');assert metadata['12288']['completed'] and sha(O/'MLP-inputs/12288.safetensors')==metadata['12288']['sha256']
pins=dict(cli['source_sha256']);pins.update({str(p):sha(p) for p in paths})
label='small-sft70-compressed-pool-add-GPU-20261018-v1'
job=dict(label=label,kind='performance',gpus=list(range(6)),cpu_threads=2,worker_threads=2,max_ram_gib=8,timeout_seconds=140,max_gpu_memory_mib={str(i):11000 for i in range(6)},environment={'PYTORCH_ALLOC_CONF':'expandable_segments:True'},command=[str(R/'benchmarks/.venv/bin/python'),str(H/'small_sft_compressed_pool_add_run.py'),'--capture',str(O/'MLP-inputs'),'--library',str(lib),'--output','/alex/gemma_swe_artifacts/small_sft70_20261016/compressed-pool-add-GPU-v1'],source_sha256=pins,decision=json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),decision='After completed CPU CLI and both complete caller-thread pool coverage proofs, screen native hidden-size torch.add on actual retained dense inputs/sparse47row incoming/mixed operands. Same CUDA operator and full32212x1536 elements; compressinput+outputstorage only, no sparse arithmetic shortcut. Before/candidate/after controls,7event+wall samples16adds each, native rawbit equality plus original FP32 .01L2/.10peak caps.',bounds='All0-5exclusive/no6; sequentialphysical0SM120and2SM89 only. Worker2x60s,queue140s2CPU2math8GiBRAM,4GiBphysicalpool/2GiBperalloc/8GiBconservativecombined/11000MiBboard. Same allocatorbinary and environment, no runtimeJIT/checkpoint/model/NCCL changes.',gate='Stoponanynativebit/FP32/cap/lifetime/cleanup failure. Assess mean AND median event AND wall gain against BOTH controls and their drift. No extrapolated layer counts or automatic model promotion; original profile123ms nativeadd budget includes shapes and phases not matched by this isolated operand screen. No MFU or quality claim.')))
p=O/(label+'.json')
with p.open('x') as f:f.write(json.dumps(job,indent=2)+'\n')
status=read(O/'compressed_pool_capability_closed_v2.json');assert status['passed']
subprocess.run([str(R/'benchmarks/.venv/bin/python'),str(H/'gpu_queue.py'),'enqueue',str(p)],check=True)
print(label)
