"""One bounded33-cache fit/performance pilot, then a separately queued CPU reader."""
from datetime import datetime,timezone
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_cache33_model as worker,large_sft_fresh_cache33_readout as reader,large_sft_whole_job_energy as whole
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
def write(path,value):
    with path.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def status():return json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True))
def available():return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
def wait(directory):
    began=time.monotonic()
    while not (directory/'receipt.json').is_file():
        assert time.monotonic()-began<21600,'Inspect existing queue entry after six-hour bound'
        time.sleep(60)
    return read(directory/'receipt.json')
label='large-sft50-cache33-model-20261020-v1';reader_label='large-sft50-cache33-reader-20261020-v1'
assert all(not (queue.DEFAULT_QUEUE/'jobs'/name).exists() for name in (label,reader_label))
control_label='large-sft50-decode-reuse-model-20261020-v1';control_plan=A/(control_label+'.plan.json');control_readout=A/'decode_reuse_readout_v1.json'
plan=read(control_plan);worker.parent.validate_plan(plan)
traffic_path=A/'GPU0_cache_traffic_readout_v1.json';traffic=read(traffic_path)
assert traffic['all16_packet_annotations_verified'] and not traffic['causal_cache_gain_proven'] and not traffic['MFU_qualified']
memory_path=A/'additional_cache_memory_review_v1.json';memory=read(memory_path)
assert {row['rank']:row['conditional_worst_record_bound_fits'] for row in memory['candidates']}=={0:False,1:False,4:True,5:True}
test=A/'cache33_CPU_v1.log';assert '4 passed in 0.33s' in test.read_text()
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='Best exact31cache/v4decode/GPU2ten-frozen-matrix-reuse/rowrelease/GPU2-only-host-lookahead pilot50.79468shortMFUhas not earned600admission. TwoGPU0forward alternatives and decode+dense fail cost, so no model integration. Fresh CPU99MBtrace attribution verifies16packets/33read-owner groups:sampled pinned DtoH5.747GB/.2044s and HtoD5.879GB/.2093s; uncachedGPU0layer20O/gate/up/down reads821MB/.02895s vs cachedlayer19O93MB/.00330s. These overlap and are not a recoverable whole-update budget or GPU4/5timings. Cheapest distinct model change is two additional LOCAL integer activation caches:GPU4layer46 andGPU5layer52,31->33; preserveglobal47/all31existing sites/GPU2allstorage and exact220adapter/nativeAVG6/clip/Adam/fixture/norms/FP64kernels/diagnostics/packetobserver. Each added site moves48384BF16values/token from raw host records to existing integer GPU codec, logically avoiding37.321GB/update of bidirectional host traffic across192830tokens if both directions were copied; this is byte accounting, not time saved. Original slots35/32/all-escape record sizes/128MiBtransient/externalKV/32MiBmargin give conditional live bounds23.467GB<22GiB and27.361GB<28GiB. GPU0/1 fail worst-record fit and are not changed. GPU4headroom is only about116MiB aftermargin; reservations/fragmentation remain unqualified, as demonstrated by failedGPU2cache32. Do not raise caps or retry unchanged afterOOM. Cheaper codec/slot/CPUtraffic proof cannot establish real allocator fit or whether avoided copies shorten synchronized full-model time, so one original720worker780controller810queue164trainer/176queueGiB26CPU2math two-update fit/cost pilot is justified. Preserve all3finiteupdates/18gradients/880endpoint checks; separate1CPU8GiB180squeuedreader audits all original closure and exact words. No profiler/input-capture/frozen-weight export/new arithmetic. Conditional byte identity permits existing short native-quality reuse only after all18/880exact; no600/long-quality/whole-jobenergy milestone claimed. Keep existingFIFO and quiet60s local receipt watches.'
cost=A/'cache33_cost_review_v1.json';write(cost,dict(decision=why,control=ref(control_readout),traffic=ref(traffic_path),memory_review=ref(memory_path),CPU_tests=ref(test),
    worker_seconds=720,controller_seconds=780,queue_seconds=810,trainer_host_GiB=164,queue_host_GiB=176,CPU_threads=26,math_threads=2,
    logical_bidirectional_host_bytes_per_added_site_per_update=2*sum(plan['operation']['actual_tokens'])*48384*2,
    actual_model_memory_admitted=False,MFU_qualified=False,training_quality_qualified=False))
paths={archive,Path(worker.__file__),Path(reader.__file__),H/'test_large_sft_fresh_cache33.py',H/'large_sft_whole_job_energy.py',cost,memory_path,test,
    traffic_path,A/'GPU0_cache_traffic_closure_v1.json',control_plan,control_readout,A/'first_principles_review_v170.json'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**plan['source_sha256'],**{str(path):ref(path)['sha256'] for path in paths}}
for path,digest in sources.items():assert ref(path)['sha256']==digest,('Unreviewed source drift',path)
plan_path=A/(label+'.plan.json');plan.update(schema='large_sft_fresh_cache33_plan_v1',job_label=label,plan_path=str(plan_path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),
    artifact_directory=str(A/label),source_sha256=sources,decision=why,token_GPU_MLP=list(worker.GPU_MLP),
    cache33_control_plan=ref(control_plan),cache33_control_readout=ref(control_readout),cache33_memory_review=ref(memory_path))
worker.validate_plan(plan);write(plan_path,plan)
control=queue.DEFAULT_QUEUE/'jobs'/control_label;job=read(control/'job.json')
job.update(label=label,source_sha256={**sources,str(plan_path):ref(plan_path)['sha256']},decision=why,
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(plan_path),'--output','{output}'])
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
began=time.monotonic()
while available()<180*2**30:
    assert time.monotonic()-began<1800,'Prepared pilot retained; original180GiBadmissionguard did not clear'
    time.sleep(60)
current=status();owners=queue.sample(queue.LAB);available_bytes=available();free=shutil.disk_usage(A).free
assert not current['paused'] and available_bytes>=180*2**30 and free>=16*2**30
write(A/'cache33_preflight_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),manifest=ref(manifest),plan=ref(plan_path),cost=ref(cost),queue_status=current,
    actual_owners_and_leases=owners,MemAvailable_bytes=available_bytes,disk_free_bytes=free,ports=subprocess.check_output(['ss','-ltn'],text=True),
    actual_model_memory_admitted=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,FIFO_preserved=True,preparer_PID=os.getpid())),flush=True)
D=queue.DEFAULT_QUEUE/'jobs'/label;receipt=wait(D);current=status()
write(A/'cache33_GPU_completion_v1.json',dict(receipt=ref(D/'receipt.json'),queue_status=current))
reader_code=None
if receipt['exit_code']==0:
    launch=read(D/'launch.json');inner=read(D/'worker/launch.json');summary=read(D/'worker/summary.json')
    assert launch['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    try:
        stop=whole.end_upper(inner,summary);delay=(stop-time.monotonic_ns())/1e9;assert delay<60
        if delay>0:time.sleep(delay+.01)
        tail=whole.snapshot(launch['uuids']);assert all(row['before_ns']>=stop for row in tail)
        write(A/'cache33_energy_tail_v1.json',dict(records=tail,job=ref(D/'job.json'),receipt=ref(D/'receipt.json'),inner_launch=ref(D/'worker/launch.json'),
            summary=ref(D/'worker/summary.json'),boot_id=launch['boot_id'],GPU_UUIDs=launch['uuids'],end_upper_ns=stop,
            helper=ref(H/'large_sft_whole_job_energy.py'),intervening_unrelated_work_only_widens_upper_bound=True,MFU_qualified=False))
    except Exception as error:write(A/'cache33_energy_tail_failure_v1.json',dict(error=f'{type(error).__name__}: {error}',GPU_receipt=ref(D/'receipt.json'),MFU_qualified=False))
    reader_sources={**job['source_sha256'],str(D/'receipt.json'):ref(D/'receipt.json')['sha256']}
    reader_job=dict(label=reader_label,kind='cpu',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=8,timeout_seconds=180,
        command=[str(R/'benchmarks/.venv/bin/python'),str(Path(reader.__file__)),'--closed',str(D),'--output','{output}/result.json'],
        source_sha256=reader_sources,decision='Read successful cache33GPUjob in bounded CPUqueue slot. Retain original deep finite/Adam/owner/packet/row/head/memory checks; compare all18actualgradient and880endpoint words to the original control; verify36additional local cache scopes. No new GPU execution or relaxed failure gate.')
    queue.validate(reader_job);reader_manifest=A/(reader_label+'.manifest.json');write(reader_manifest,reader_job)
    write(A/'cache33_reader_preflight_v1.json',dict(manifest=ref(reader_manifest),queue_status=status(),CPU_only=True))
    queue.enqueue(queue.DEFAULT_QUEUE,reader_job);print(json.dumps(dict(reader_enqueued=True,label=reader_label)),flush=True)
    C=queue.DEFAULT_QUEUE/'jobs'/reader_label;reader_receipt=wait(C);reader_code=reader_receipt['exit_code']
    if reader_code==0:
        report=read(C/'worker/result.json');assert report['passed'] and report['all18_owned_gradient_words_exact'] and report['all880_endpoint_words_exact'] and report['additional_cache_scopes_checked']==36
        with (A/'cache33_readout_v1.json').open('xb') as file:file.write((C/'worker/result.json').read_bytes())
    write(A/'cache33_reader_closure_v1.json',dict(receipt=ref(C/'receipt.json'),queue_status=status(),readout=ref(A/'cache33_readout_v1.json') if reader_code==0 else None))
else:write(A/'cache33_energy_tail_failure_v1.json',dict(receipt=ref(D/'receipt.json'),reason='FailedGPUjob; no successful whole-job energy claim'))
write(A/'cache33_watcher_v1.json',dict(receipt=receipt,reader_exit_code=reader_code,MFU_qualified=False))
print(json.dumps(dict(complete=True,GPU_exit_code=receipt['exit_code'],reader_exit_code=reader_code)),flush=True)
