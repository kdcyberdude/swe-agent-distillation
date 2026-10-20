"""Queue one bounded CPU salvage of the failed GPU0 profile; never repeat training."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_GPU0_failed_profile_analysis as worker
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
def write(path,value):
    with path.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-GPU0-failed-profile-analysis-20261020-v1';assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
producer=queue.DEFAULT_QUEUE/'jobs/large-sft50-GPU0-packet-profile-20261020-v2'
control=queue.DEFAULT_QUEUE/'jobs/large-sft50-decode-reuse-model-20261020-v1'
worker.failed_run(producer)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
test=A/'GPU0_failed_profile_CPU_v1.log';assert '3 passed' in test.read_text()
records=[producer/name for name in ('job.json','launch.json','receipt.json','worker/summary.json')]
records.extend(producer/'worker'/f'rank{rank}.{name}.json' for rank in range(6) for name in ('result','boot'))
records.extend(control/'worker'/f'rank{rank}.result.json' for rank in range(6));records.append(control/'receipt.json')
inputs=dict(producer=str(producer),control=str(control),control_readout=ref(A/'decode_reuse_readout_v1.json'),records=[ref(path) for path in records])
data=A/'GPU0_failed_profile_input_manifest_v1.json';write(data,inputs)
decision='GPU0profilev2 retained all26warm actual incoming tensors and16joined packet samples before rank0 failed the original completion-observer hook-ownership guard during close. All6workers/controller are dead; no canonical endpoint was exported and final async diagnostics were not joined. Preserve full-model failure. Cheapest next evidence is CPU-only integrity/finite checks of actualBF16 payloads, all490 immutable producer source pins, initial adapter/scalar identity, honest independent18gradient comparisons, and actualCUDA launch-correlation packet attribution. No successful full-model reader is fabricated or relaxed. Only intact inputs admitted for later operationFP64 research; no training quality, MFU or whole-update causal/idle budget claim. ThreeCPU corruption/failure/signed-zero regressions pass. OneCPU/noGPU/16GiBRAM-AS/180CPUsec/230alarm/240queue-sec; approximately5GiBread including1.1GiBcapture,18gradients+control and99MBtrace, no new caches/weights/checkpoints. Source-pin small records, verify retained large data against their original hashes at runtime. Append existingFIFO and retain all failures.'
cost=A/'GPU0_failed_profile_cost_review_v1.json';write(cost,dict(decision=decision,CPU_threads=1,host_GiB=16,CPU_seconds=180,wall_seconds=240,
    source_run_complete=False,MFU_qualified=False,CPU_tests=ref(test),input_manifest=ref(data)))
paths={archive,Path(worker.__file__),H/'large_sft_fresh_GPU0_packet_trace_analysis.py',H/'large_sft_fresh_GPU2_kernel_trace_analysis.py',
    H/'large_sft_transport_trace_analysis.py',H/'test_large_sft_fresh_GPU0_failed_profile_analysis.py',Path(queue.__file__),R/'benchmarks/gpu_setup/run.py',
    data,cost,test,A/'decode_reuse_readout_v1.json',*records}
job=dict(label=label,kind='cpu',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=16,timeout_seconds=240,
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--manifest',str(data),'--output','{output}/result.json'],
    source_sha256={str(path):ref(path)['sha256'] for path in paths},decision=decision)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True))
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
assert available>=20*2**30 and shutil.disk_usage(A).free>=4*2**30
preflight=A/'GPU0_failed_profile_preflight_v1.json';write(preflight,dict(manifest=ref(manifest),cost=ref(cost),queue_status=status,MemAvailable_bytes=available))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,FIFO_preserved=True,preparer_PID=os.getpid())),flush=True)
D=queue.DEFAULT_QUEUE/'jobs'/label;began=time.monotonic()
while not (D/'receipt.json').is_file():
    assert time.monotonic()-began<21600,'CPU wait bound reached; inspect the existing queue entry'
    time.sleep(60)
receipt=read(D/'receipt.json');result=None
if receipt['exit_code']==0:
    result=read(D/'worker/result.json');assert result['admitted_for_operation_FP64_screen'] and not result['model_admitted']
    with (A/'GPU0_failed_profile_operation_salvage_v1.json').open('xb') as file:file.write((D/'worker/result.json').read_bytes())
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True))
write(A/'GPU0_failed_profile_analysis_closure_v1.json',dict(receipt=ref(D/'receipt.json'),queue_status=status,
    result=ref(D/'worker/result.json') if result else None,source_run_complete=False,model_admitted=False,MFU_qualified=False))
print(json.dumps(dict(complete=True,CPU_exit_code=receipt['exit_code'],operation_data_verified=bool(result))),flush=True)
