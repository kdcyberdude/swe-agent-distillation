"""One changed-affinity common600 trial and a separately queued strict CPU reader."""
from datetime import datetime,timezone
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_cache33_sustained_run as worker,large_sft_fresh_cache33_sustained_readout as auditor,large_sft_whole_job_energy as whole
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
        assert time.monotonic()-began<21600,'Inspect the existing queue entry after six-hour bound'
        time.sleep(60)
    return read(directory/'receipt.json')
label='large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v1';reader_label='large-sft50-cache33-isolatedCPU-sustained-reader-seed7-20261020-v1'
assert all(not (queue.DEFAULT_QUEUE/'jobs'/name).exists() for name in (label,reader_label))
control_label='large-sft50-cache33-model-20261020-v1';control_plan=A/(control_label+'.plan.json');control_readout=A/'cache33_readout_v1.json'
plan=read(control_plan);worker.worker.pilot.validate_plan(plan);proof=read(control_readout)
assert proof['passed'] and proof['measured_loop_MFU_percent']>50 and proof['all18_owned_gradient_words_exact'] and proof['all880_endpoint_words_exact']
assert proof['total_cache_sites']==33 and proof['actual_packet_completion_GPU_execution_verified']
ready=A/'counter_CPU_readiness_v2.json';counter=read(ready);assert counter['all_offline_checks_passed'] and counter['GPU_calls']==0
for item in [counter['collector_source'],counter['binary'],counter['build'],*counter['libraries'],counter['loaded_driver']]:assert ref(item['path'])['sha256']==item['sha256']
tests=[A/'cache33_CPU_v1.log',A/'cache33_long_CPU_v1.log',A/'cache33_sustained_CPU_v1.log']
for path,expected in zip(tests,['4 passed in 0.33s','2 passed in 0.34s','3 passed in 0.36s'],strict=True):assert expected in path.read_text()
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
CPU=A/'cache33_collector_CPU_isolation_v1.json';cpu=dict(queue_CPUs=worker.QUEUE_CPUs,trainer_CPUs=worker.TRAINER_CPUs,
    collector_CPUs=worker.COLLECTOR_CPUs,topology=worker.topology())
worker.partition(worker.QUEUE_CPUs,cpu);write(CPU,cpu)
why='Closed33cachepilot50.959126percent/103.561739s2updatespassesalloriginalfinite/Adam/SHA/row/head/observer/36newcache-scopechecks and all18gradient/880endpointwords exactly. Peak151.455GiBtrainer, originalGPUcapsincludingGPU4reserved+external21.896GiBverified. The.164MFUpointchangevs31cache is small and wholequeue345.22svs315.49s is longer; no causal gain or wholejob improvement claimed. Earlier50.304short/48.263partiallongrunimplies52.115shortempiricalmargin, which thispilot does not meet; retain that warning rather than treat it as a passing measurement. New concrete hypothesis: original26CPUcontroller gives trainer0..23physicalcores and sixPMcollectors24/25SMTsiblingsoftrainer0/1. Native retained CPUtopology confirms this overlap. This owned job instead uses24trainerlogicalCPUs0..21+24/25 across22physicalcores and collectorCPUs22/23 on two separatephysicalcores; same26CPUreservation, math2threads, source-pinned topology guards and launch proof. No OS/global-affinity/GPU6/service changes, no collector/graphics-owner whitelist or weakened counter guard. CollectorCPUinterference remains a hypothesis, not a proven explanation or promised speedup. One changed-context600trial is justified: only full common600 resolves actual sustained throughput/counter integrity/all10windows and yields a longer real optimizer endpoint for matchednativequality; another2updatepilot cannot close these requirements. This does not lower the final actual>50MFU acceptance or any numerical/quality/measurement gate. Same33integercache/v4decode/GPU2rowrelease/tenfrozenweights/GPU2-onlylookahead/objective/AVG6/clip/Adam/220adapters/source/helperbytechecks. Original seed7initialCPUaudit and all60checkpoint scalars. First all6common600afterwarm,max20updates;1220worker1280controller1310queue164trainer176queueGiB26CPU2math,192GiBMemAvailable/20GiBdiskguard. OriginalPM20ms65000samples256MiBimages1GiBRSS120CPUsec and strict owner/DRAM/PCIe/cumulativeenergy/readout unchanged. Shortproofcannotguaranteelongallocatorfit; fail originalcaps rather than retry/increase them. CPU tests4pilot+2long+3controllerreaderpass. Onlyadapter/Adamendpointandowneddiagnostics, no frozen-model export. Strict separatelyqueuedCPUreader300s16GiB1CPU aftersuccessfulGPUreceipt, wholejobenergytailseparatelybracketed. Longer qualityseeds7/11 and equivalent-qualitywholejobtime-energyremainunqualified. AppendFIFO; quiet60slocalterminalreceiptwatcher. No blind repeat of oldfailed600configuration.'
cost=A/'cache33_sustained_seed7_cost_review_v1.json';write(cost,dict(job_label=label,seed=7,decision=why,admit_one_bounded_sustained_run=True,
    worker_seconds=1220,controller_seconds=1280,queue_seconds=1310,trainer_host_GiB=164,queue_host_GiB=176,
    actual_observer_control=ref(control_readout),counter_CPU_readiness=ref(ready),collector_CPU_isolation=ref(CPU),
    all_original_diagnostics_retained=True,CPU_tests=[ref(path) for path in tests],historical_empirical_margin_met=False,
    causal_affinity_gain_proven=False,matched_longer_quality_qualified=False,MFU_qualified=False))
audit_path=A/'matched_initial_adapter_CPU_audit_v1.json';audit=read(audit_path)
paths={archive,Path(worker.__file__),Path(worker.worker.__file__),Path(auditor.__file__),H/'large_sft_whole_job_energy.py',cost,CPU,control_plan,control_readout,ready,audit_path,
    H/'research/baseline32k-large-SFT600-observer-query600-readout-v1.py',H/'test_large_sft_fresh_cache33.py',H/'test_large_sft_fresh_cache33_long_worker.py',H/'test_large_sft_fresh_cache33_sustained.py',*tests}
for key in ('metadata','native_initializer'):paths.add(Path(audit[key]['path']))
for item in [counter['collector_source'],counter['binary'],counter['build'],*counter['libraries']]:
    path=Path(item['path'])
    if path.is_relative_to(R):paths.add(path)
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**plan['source_sha256'],**{str(path):ref(path)['sha256'] for path in paths}}
for path,digest in sources.items():assert ref(path)['sha256']==digest,('Unreviewed source drift',path)
plan_path=A/(label+'.plan.json');plan.update(schema='large_sft_fresh_cache33_isolatedCPU_sustained_plan_v1',job_label=label,plan_path=str(plan_path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),
    artifact_directory=str(A/label),source_sha256=sources,decision=why,seed=7,mode='sustained',minimum_seconds=600,updates=20,cost=dict(worker.COST),
    stopping_policy='first_all6_common600_after_warmup_max20_updates',sustained_control_plan=ref(control_plan),sustained_control_readout=ref(control_readout),
    sustained_cost_review=ref(cost),matched_initial_adapter_CPU_audit=ref(audit_path),collector_CPU_isolation=ref(CPU))
worker.validate_plan(plan);write(plan_path,plan)
control=queue.DEFAULT_QUEUE/'jobs'/control_label;job=read(control/'job.json')
job.update(label=label,decision=why,max_ram_gib=176,timeout_seconds=1310,source_sha256={**sources,str(plan_path):ref(plan_path)['sha256']},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(plan_path),'--output','{output}'])
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
began=time.monotonic()
while available()<192*2**30:
    assert time.monotonic()-began<1800,'Prepared sustained run retained;192GiB admission guard did not clear'
    time.sleep(60)
current=status();owners=queue.sample(queue.LAB);memory=available();free=shutil.disk_usage(A).free
assert not current['paused'] and memory>=192*2**30 and free>=20*2**30
write(A/'cache33_sustained_seed7_preflight_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),plan=ref(plan_path),manifest=ref(manifest),cost=ref(cost),queue_status=current,
    actual_owners_and_leases=owners,MemAvailable_bytes=memory,disk_free_bytes=free,ports=subprocess.check_output(['ss','-ltn'],text=True),MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,FIFO_preserved=True,preparer_PID=os.getpid())),flush=True)
D=queue.DEFAULT_QUEUE/'jobs'/label;receipt=wait(D);write(A/'cache33_sustained_seed7_GPU_completion_v1.json',dict(receipt=ref(D/'receipt.json'),queue_status=status()))
reader_code=None
if receipt['exit_code']==0:
    try:
        launch=read(D/'launch.json');inner=read(D/'worker/launch.json');summary=read(D/'worker/summary.json');assert launch['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        stop=whole.end_upper(inner,summary);delay=(stop-time.monotonic_ns())/1e9;assert delay<60
        if delay>0:time.sleep(delay+.01)
        tail=whole.snapshot(launch['uuids']);assert all(row['before_ns']>=stop for row in tail)
        write(A/'cache33_sustained_seed7_energy_tail_v1.json',dict(records=tail,job=ref(D/'job.json'),receipt=ref(D/'receipt.json'),inner_launch=ref(D/'worker/launch.json'),summary=ref(D/'worker/summary.json'),
            boot_id=launch['boot_id'],GPU_UUIDs=launch['uuids'],end_upper_ns=stop,helper=ref(H/'large_sft_whole_job_energy.py'),intervening_unrelated_work_only_widens_upper_bound=True,MFU_qualified=False))
    except Exception as error:write(A/'cache33_sustained_seed7_energy_tail_failure_v1.json',dict(error=f'{type(error).__name__}: {error}',MFU_qualified=False))
    reader_job=dict(label=reader_label,kind='cpu',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=16,timeout_seconds=300,
        command=[str(R/'benchmarks/.venv/bin/python'),str(Path(auditor.__file__)),'--closed',str(D),'--output','{output}/result.json'],
        source_sha256={**job['source_sha256'],str(D/'receipt.json'):ref(D/'receipt.json')['sha256']},
        decision='Strict CPU-only original common600 source/native-work/all-update/payload/DRAM/PCIe/energy audit, additional33cache/row/head/weight/CPUaffinitylifetime checks. No collector/owner/integrity gate relaxation; a successful GPU receipt is required. Bounded1CPU16GiB300s, no additional training or quality claim.')
    queue.validate(reader_job);reader_manifest=A/(reader_label+'.manifest.json');write(reader_manifest,reader_job)
    write(A/'cache33_sustained_seed7_reader_preflight_v1.json',dict(manifest=ref(reader_manifest),queue_status=status(),CPU_only=True))
    queue.enqueue(queue.DEFAULT_QUEUE,reader_job);print(json.dumps(dict(reader_enqueued=True,label=reader_label)),flush=True)
    C=queue.DEFAULT_QUEUE/'jobs'/reader_label;reader_receipt=wait(C);reader_code=reader_receipt['exit_code']
    if reader_code==0:
        result=read(C/'worker/result.json');assert result['passed'] and result['actual_GPU_execution_source_and_all_update_diagnostics_verified']
        with (A/'cache33_sustained_seed7_readout_v1.json').open('xb') as file:file.write((C/'worker/result.json').read_bytes())
    write(A/'cache33_sustained_seed7_reader_closure_v1.json',dict(receipt=ref(C/'receipt.json'),queue_status=status(),readout=ref(A/'cache33_sustained_seed7_readout_v1.json') if reader_code==0 else None))
else:write(A/'cache33_sustained_seed7_energy_tail_failure_v1.json',dict(receipt=ref(D/'receipt.json'),reason='FailedGPUjob; no successful energy claim'))
write(A/'cache33_sustained_seed7_watcher_v1.json',dict(receipt=receipt,reader_exit_code=reader_code,MFU_qualified=False))
print(json.dumps(dict(complete=True,GPU_exit_code=receipt['exit_code'],reader_exit_code=reader_code)),flush=True)
