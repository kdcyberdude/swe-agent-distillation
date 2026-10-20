"""Bound a CPU-only copy attribution and conservative extra-cache memory review."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_GPU0_cache_traffic_analysis as worker
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
def write(path,value):
    with path.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def status():return json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True))
label='large-sft50-GPU0-cache-traffic-20261020-v1';assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
test=A/'GPU0_cache_traffic_CPU_v1.log';assert '2 passed' in test.read_text()
salvage_path=A/'GPU0_failed_profile_operation_salvage_v1.json';salvage=read(salvage_path)
assert salvage['admitted_for_operation_FP64_screen'] and not salvage['model_admitted']
trace=salvage['profile']['trace'];assert ref(trace['path'])==trace
control=queue.DEFAULT_QUEUE/'jobs/large-sft50-decode-reuse-model-20261020-v1'
plan=read(A/'large-sft50-decode-reuse-model-20261020-v1.plan.json');memory=[]
for rank,layer in ((0,20),(1,35),(4,46),(5,52)):
    result=read(control/'worker'/f'rank{rank}.result.json')
    slots=max(row['host'][str(layer)]['peak_live_slots'] for row in result['overlap_lifetimes'])
    extra=slots*(2*1024*48384+4*(1024*48384//128));scratch=128*2**20
    bound=result['peak_GPU_allocated_bytes']+result['external_KV_physical_bytes']+extra+scratch
    cap=plan['effective_allocator_caps_bytes'][str(rank)];margin=plan['Torch_quota_rounding_margin_bytes']
    memory.append(dict(rank=rank,proposed_layer=layer,slots=slots,baseline_peak_allocated_bytes=result['peak_GPU_allocated_bytes'],
        external_KV_bytes=result['external_KV_physical_bytes'],worst_all_escape_additional_record_bytes=extra,scratch_allowance_bytes=scratch,
        conditional_live_bytes=bound,original_cap_bytes=cap,original_margin_bytes=margin,
        conditional_worst_record_bound_fits=bound<cap-margin,actual_model_memory_admitted=False,
        reservation_and_fragmentation_qualified=False,source=ref(control/'worker'/f'rank{rank}.result.json')))
memory_path=A/'additional_cache_memory_review_v1.json';write(memory_path,dict(candidates=memory,control=ref(A/'decode_reuse_readout_v1.json'),
    GPU2_failed_cache32_preserved=ref(A/'rows_cache32_memory_review_v1.json'),GPU2_retry_admitted=False,
    decision='Native launch and decode+dense forward candidates all fail speed. Extra integer GPU activation caches preserve arithmetic and can reduce actual raw-host field traffic. Use measured live slots with absolute all-escape record sizes and128MiB transient allowance, retaining original externalKV/logicalcaps/32MiBmargin. GPU0/1 do not fit this conditional worst-record bound; do not admit them on neighboring-layer compression guesses. GPU4layer46 andGPU5local52 are conditional candidates only. HistoricalGPU2cache32fit still OOMed from allocation/reservation behavior, so these bounds are not fullmodel memory proofs. CPU trace attribution is cheaper evidence before deciding whether one bounded model fit/performance screen is warranted. No GPU admission here.'))
decision='CPU-only attribution of retained99MB GPU0trace copies to real runtime correlations and sampled read_host/read_encoded owners, all CPU/autograd threads for packet totals and owner own-thread for field identity. Include delayed GPU execution; distinguish unassigned prefetch copies, overlapping owner sums and intentional collection gaps. No whole-update/causal/idle/copy-removability or cache-speedup claim. Reuse intact failed-run profile after salvage, never call it a successful model closure. TwoCPUengine-thread/delayed-copy/bytes/foreign-GPU/coverage regressions. OneCPU/noGPU/4GiBRAM8GiBAS60CPUsec85alarm90queue-sec, <=512MiBtrace, no tensors/weights exported. Conservative four-site worst-record memory review rejectsGPU0/1 on originalcaps; GPU4/GPU5onlyconditional, GPU2unchangedfailedcache32notretried. PreserveFIFO and all failures.'
cost=A/'GPU0_cache_traffic_cost_review_v1.json';write(cost,dict(decision=decision,CPU_tests=ref(test),memory_review=ref(memory_path),
    trace=trace,salvage=ref(salvage_path),CPU_threads=1,host_GiB=4,CPU_seconds=60,wall_seconds=90,MFU_qualified=False))
paths={archive,Path(worker.__file__),H/'large_sft_fresh_GPU0_packet_trace_analysis.py',H/'large_sft_fresh_GPU2_kernel_trace_analysis.py',
    H/'large_sft_transport_trace_analysis.py',H/'test_large_sft_fresh_GPU0_cache_traffic_analysis.py',H/'gpu_queue.py',R/'benchmarks/gpu_setup/run.py',
    cost,test,memory_path,salvage_path,A/'decode_reuse_readout_v1.json'}
job=dict(label=label,kind='cpu',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=4,timeout_seconds=90,
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--trace',trace['path'],'--trace-sha256',trace['sha256'],'--output','{output}/result.json'],
    source_sha256={str(path):ref(path)['sha256'] for path in paths},decision=decision)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
current=status();available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
assert available>=8*2**30 and shutil.disk_usage(A).free>=2*2**30
write(A/'GPU0_cache_traffic_preflight_v1.json',dict(queue_status=current,manifest=ref(manifest),MemAvailable_bytes=available))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,preparer_PID=os.getpid())),flush=True)
D=queue.DEFAULT_QUEUE/'jobs'/label;began=time.monotonic()
while not (D/'receipt.json').is_file():
    assert time.monotonic()-began<21600,'Inspect existing CPU queue entry'
    time.sleep(60)
receipt=read(D/'receipt.json');result=None
if receipt['exit_code']==0:
    result=read(D/'worker/result.json');assert result['all16_packet_annotations_verified'] and not result['causal_cache_gain_proven']
    with (A/'GPU0_cache_traffic_readout_v1.json').open('xb') as file:file.write((D/'worker/result.json').read_bytes())
current=status();write(A/'GPU0_cache_traffic_closure_v1.json',dict(receipt=ref(D/'receipt.json'),queue_status=current,
    readout=ref(A/'GPU0_cache_traffic_readout_v1.json') if result else None,MFU_qualified=False))
print(json.dumps(dict(complete=True,CPU_exit_code=receipt['exit_code'],sampled_copy_attribution_complete=bool(result))),flush=True)
