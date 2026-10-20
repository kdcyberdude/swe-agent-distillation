"""Quiet bounded successor: analyze successful v2 trace in a CPU queue slot."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_GPU0_packet_trace_analysis as worker
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with Path(p).open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-GPU0-packet-analysis-20261020-v1';producer=queue.DEFAULT_QUEUE/'jobs/large-sft50-GPU0-packet-profile-20261020-v2'
assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
began=time.monotonic();print(json.dumps(dict(preparer_PID=os.getpid(),producer=producer.name,poll_seconds=60)),flush=True)
while not (A/'GPU0_packet_profile_watcher_v2.json').is_file():
    if (producer/'receipt.json').is_file() and read(producer/'receipt.json')['exit_code']!=0:break
    assert time.monotonic()-began<21600,'Producer wait reached six-hour bound; do not restart it'
    time.sleep(60)
receipt=read(producer/'receipt.json');watcher=read(A/'GPU0_packet_profile_watcher_v2.json') if (A/'GPU0_packet_profile_watcher_v2.json').is_file() else {}
if receipt['exit_code']!=0 or watcher.get('reader_exit_code')!=0:
    write(A/'GPU0_packet_analysis_declined_v1.json',dict(producer_receipt=ref(producer/'receipt.json'),reader_outcome=watcher,
        reason='Inspect retained producer/reader failure; no repeated GPU work or speculative trace qualification'))
    print(json.dumps(dict(enqueued=False,producer_or_reader_failed=True)));sys.exit(0)
proof_path=A/'GPU0_packet_profile_readout_v2.json';proof=read(proof_path)
assert proof['passed'] and proof['instrumented_kernel_trace_closed'] and proof['profile_excluded_from_performance_promotion']
assert proof['all18_owned_gradient_words_exact'] and proof['all880_endpoint_words_exact']
trace=producer/'worker/rank0.packet-kernels.json';assert trace.resolve()==Path(proof['GPU0_packet_kernel_profile']['trace']['path']).resolve()
assert 0<trace.stat().st_size<=512*2**20 and sha(trace)==proof['GPU0_packet_kernel_profile']['trace']['sha256']
decision='Verify actual16packet annotations and launch-correlated GPU0 kernels on all CPU/autograd threads; attribute native VJP/decode kernels by same-thread owner annotations and real correlation IDs, including GPU execution after CPU annotation ends. Report sample geometry/effective native GEMM rates, not MFU or whole-update busy/idle budgets; collection gaps are intentional. Producer all18gradients/880states exact and profile closed. TwoCPUregressions.18s exercise delayed kernels/engine thread/natural tail and reject missing correlations/foreign GPUs. OneCPU/noGPU/12GiBRSS-AS/120CPUsec/170alarm/180queue-sec,512MiBtrace maximum; representative data parser, no additional training/math/kernel/quality admission. Preserve failures. Source-pin producer proof and alias trace bytes. AppendCPUqueueFIFO after prior work.'
cost=A/'GPU0_packet_analysis_cost_review_v1.json';write(cost,dict(decision=decision,producer=ref(proof_path),trace=ref(trace),CPU_tests='2passed0.18s',
    CPU_threads=1,host_GiB=12,CPU_seconds=120,wall_seconds=180,trace_max_bytes=512*2**20,MFU_qualified=False))
paths={archive,Path(worker.__file__),H/'large_sft_fresh_GPU2_kernel_trace_analysis.py',H/'large_sft_transport_trace_analysis.py',
    H/'test_large_sft_fresh_GPU0_packet_trace_analysis.py',Path(queue.__file__),R/'benchmarks/gpu_setup/run.py',proof_path,trace,cost,producer/'job.json',producer/'receipt.json'}
sources={str(path):sha(path) for path in paths}
job=dict(label=label,kind='cpu',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=12,timeout_seconds=180,
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--readout',str(proof_path),'--output','{output}/result.json'],
    source_sha256=sources,decision=decision)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True))
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
assert available>=16*2**30 and shutil.disk_usage(A).free>=4*2**30
preflight=A/'GPU0_packet_analysis_preflight_v1.json';write(preflight,dict(manifest=ref(manifest),cost_review=ref(cost),queue_status=status,MemAvailable_bytes=available,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,FIFO_preserved=True)),flush=True)
D=queue.DEFAULT_QUEUE/'jobs'/label
while not (D/'receipt.json').is_file():
    assert time.monotonic()-began<21600,'CPU successor wait reached six-hour bound'
    time.sleep(60)
receipt=read(D/'receipt.json');result=None
if receipt['exit_code']==0:
    result=read(D/'worker/result.json');assert result['all16_packet_annotations_and_correlated_CUDA_kernels_verified'] and not result['MFU_qualified']
    with (A/'GPU0_packet_trace_analysis_v1.json').open('xb') as file:file.write((D/'worker/result.json').read_bytes())
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True))
write(A/'GPU0_packet_analysis_closure_v1.json',dict(receipt=ref(D/'receipt.json'),queue_status=status,
    result=ref(D/'worker/result.json') if result else None,actual_trace_coverage_verified=bool(result),MFU_qualified=False))
print(json.dumps(dict(complete=True,CPU_exit_code=receipt['exit_code'],actual_trace_coverage_verified=bool(result))),flush=True)
