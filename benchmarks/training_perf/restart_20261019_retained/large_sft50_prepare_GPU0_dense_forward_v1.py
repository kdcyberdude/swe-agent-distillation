"""Reuse the successful native ABI build; count v4 decode in a dense forward screen."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_GPU0_dense_forward_probe as worker
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
def write(path,value):
    with path.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def status():return json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True))
label='large-sft50-GPU0-dense-forward-screen-20261020-v1';assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
prior=A/'GPU0_Marlin_forward_readout_v1.json';closed=read(prior)
assert closed['complete'] and not closed['passed'] and closed['native_fixed_FP64_and_semantic_passed']
assert all(row['all_proxy_FP64_zero_basis_and_tails_passed'] and row['speedup']<1 for row in closed['modes'])
test=A/'GPU0_dense_forward_CPU_v1.log';assert '5 passed' in test.read_text()
old=read(A/'large-sft50-GPU0-Marlin-forward-screen-20261020-v1.plan.json')
decision='Native GPU0alternate64row128-thread and48rowtwoCTA families pass every fixed forwardFP64/zero/basis/tail gate but are slower:aggregate.85792/.91752, so no modelintegration. GPU0actualpacketforwardMarlin remains substantial. Cheapest distinct hypothesis uses current faster v4 prepared-weight decoder plus native BF16/F32 GEMM for first-forwardMLP, measuring every decode; earlier raw-decode/differentgeometry proposals do not qualify or reject this current cost. Reuse successful CPUcompiled native170ABI baseline and actual layer20gate_up/down checkpoint weights. Same14seededBF16proxy cases/all6natural tails/full-coordinate FP64L2.005/excess.02/0outliers/zero+basis/rotated5x8 timings. Verify every grouped v4decodedBF16weight word against unchanged original-axis raw decode. Mode1includes fresh v4decode plus BF16GEMM each call; mode2cachedBF16GEMM only diagnoses decode tax and is never shortlisted because full-stage BF16residency exceeds unproven memory allowance. Preserve >=1.05fullaggregate/<=1.05eachfullcase/>1s conditional12layer186fullpacketgain after nonpositive-onlytailcredit. Inputs explicitly seeded forward proxies; retained26actualGPU0derivatives are not mislabeled as forward activations. No actual-model/quality/MFU/hardwarebound gain claimed. SamephysicalGPU0only/all0-5exclusive/no6,2CPU8GiBhost8GiBTorch220worker250queue; no CUDA kernel compilation, no training updates/weight exports. A failed standalone cost rejects this path; a positive requires actual input/wholemodel memory/performance/quality. OneFIFOwindow, reuse all unchanged native launcher controls and preserve failures.'
cost=A/'GPU0_dense_forward_cost_review_v1.json';write(cost,dict(decision=decision,CPU_tests=ref(test),rejected_native_families=ref(prior),
    decode_cost_included=True,cached_dense_model_admission=False,GPU_seconds=250,host_GiB=8,GPU_GiB=8,model_integration_admitted=False,MFU_qualified=False))
sources=dict(old['source_sha256'])
paths={archive,Path(worker.__file__),H/'test_large_sft_fresh_GPU0_dense_forward_probe.py',cost,test,prior,A/'decode_v4_readout_v1.json'}
paths.update(H/name for name in ('large_sft_marlin_weight_decode_v4.py','large_sft_marlin_weight_decode_v3.py','large_sft_marlin_weight_decode_v2.py','large_sft_marlin_weight_decode.py'))
sources.update({str(path):ref(path)['sha256'] for path in paths})
for path,digest in sources.items():assert ref(path)['sha256']==digest,('Unreviewed source drift',path)
plan={**old,'source_sha256':sources,'decision':decision,'decode_v4_operation':ref(A/'decode_v4_readout_v1.json'),
    'dense_cached_is_diagnostic_only':True,'mode1_includes_every_weight_decode':True}
worker.validate(plan);plan_path=A/(label+'.plan.json');write(plan_path,plan)
job=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=2,worker_threads=2,max_ram_gib=8,timeout_seconds=250,
    environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},max_gpu_memory_mib={str(index):10*1024 if index==0 else 2048 for index in range(6)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(plan_path),'--output','{output}'],
    source_sha256={**sources,str(plan_path):ref(plan_path)['sha256']},decision=decision)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
current=status();owners=queue.sample(queue.LAB)
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
assert not current['paused'] and available>=16*2**30 and shutil.disk_usage(A).free>=4*2**30
write(A/'GPU0_dense_forward_preflight_v1.json',dict(manifest=ref(manifest),plan=ref(plan_path),queue_status=current,
    actual_owners_and_leases=owners,MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,
    ports=subprocess.check_output(['ss','-ltn'],text=True),model_integration_admitted=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,FIFO_preserved=True,preparer_PID=os.getpid())),flush=True)
D=queue.DEFAULT_QUEUE/'jobs'/label;began=time.monotonic()
while not (D/'receipt.json').is_file():
    assert time.monotonic()-began<21600,'Inspect existing queue entry after six-hour wait bound'
    time.sleep(60)
receipt=read(D/'receipt.json');result=None
if receipt['exit_code']==0:
    raw=read(D/'worker/result.json');assert raw['complete'] and raw['source_sha256']==sources
    assert raw['physical_gpu']==0 and raw['policy']==worker.POLICY and raw['updates']==raw['actual_SFT_FLOPs_credited']==0
    assert raw['peak_GPU_reserved_bytes']<=8*2**30 and raw['peak_host_RSS_bytes']<=8*2**30
    launch=read(D/'launch.json');assert launch['job_sha256']==ref(D/'job.json')['sha256'] and launch['source_sha256']==job['source_sha256']
    for digest in set(job['source_sha256'].values()):assert ref(D/'sources'/digest)['sha256']==digest
    result=dict(schema='large_sft_GPU0_dense_forward_operation_readout_v1',complete=True,**worker.summarize(raw['cases']),
        job=ref(D/'job.json'),receipt=ref(D/'receipt.json'),result=ref(D/'worker/result.json'),scope=worker.__doc__)
    write(A/'GPU0_dense_forward_readout_v1.json',result)
current=status();write(A/'GPU0_dense_forward_closure_v1.json',dict(receipt=ref(D/'receipt.json'),queue_status=current,
    operation_readout=ref(A/'GPU0_dense_forward_readout_v1.json') if result else None,MFU_qualified=False))
print(json.dumps(dict(complete=True,GPU_exit_code=receipt['exit_code'],decode_included_candidate_shortlisted=result['passed'] if result else False)),flush=True)
