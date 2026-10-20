"""Bounded measurement-observer cadence screen; preserve exact training."""
from datetime import datetime,timezone
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_cache33_poll10_model as worker,large_sft_fresh_cache33_poll10_readout as reader,large_sft_whole_job_energy as whole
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
        assert time.monotonic()-began<21600,'Inspect existing queue entry; no duplicate'
        time.sleep(60)
    return read(directory/'receipt.json')
label='large-sft50-cache33-poll10-model-20261020-v1';reader_label='large-sft50-cache33-poll10-reader-20261020-v1'
assert all(not (queue.DEFAULT_QUEUE/'jobs'/name).exists() for name in (label,reader_label))
control_label='large-sft50-cache33-model-20261020-v1';control_plan=A/(control_label+'.plan.json');control_readout=A/'cache33_readout_v1.json'
plan=read(control_plan);worker.parent.validate_plan(plan)
test=A/'cache33_poll10_CPU_v1.log';assert '3 passed' in test.read_text()
observer_test=A/'completion_poll10_CPU_v1.log';assert '3 passed' in observer_test.read_text()
review_path=A/'first_principles_review_v173.json';review=read(review_path);assert review['valid_common600'] and review['common600_MFU_percent']<50
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
evidence_path=A/'completion_poll_sensitivity_readout_v1.json';worker.validate_poll_evidence(read(evidence_path))
why="Valid common60049.47919percent needs about1percentmorethroughput; mean complete update53.3162s is.5421s above50percent limit. Physical-core pilot50.87309short vs50.95913control passes all18gradient/880endpoint words but shows no gain, so it is not promoted. Retained5.791sGPU0trace has18066cudaEventQuery calls across main/autograd/other threads; no observer-specific attribution or causal saving is established. Original measurement observer sleeps1ms between unsuccessful queries. This one-factor pilot uses10ms only in that measurement thread. Original observe bytecode, owning-device selection, FIFO event order, every successful query and subsequent upper timestamp, submission/error/8192queue/shutdown code stay identical; interGPU work-progress polling and hardwarePM20/100ms owner policy are unchanged. The original actualGPU query witness remains required by control admission. CPU3observer+3model/readerchecks pass. Closed CPU sensitivity exactly reproduces current600/all10windows, then adds1/5/10/20ms positive upper delays; full600 credit remains49.47919 while some minute credits decrease. This is resolution evidence, not a speed projection or permission to count unfinished work. Preserve all33caches/v4decode/GPU2rowrelease/tenfrozenweights/GPU2-onlylookahead, objective, AVG6/clip/Adam, arithmetic, diagnostics and memory caps. One original720worker780controller810queue164trainer176queueGiB26CPU2math two-update actual-model cost screen is justified; compare every18gradient/880endpoint word and verify all6actual10ms bindings. Observed short>=51.5percent is an empirical next-screen target given current short-to-long ratio, never a guarantee or substitute for an actual above50common600. No broad or per-rank CPU-placement change, noGPU6/service change, no frozen-model export. Separate1CPU8GiB180s strict reader only after GPU success; preserveFIFO and quiet60s receipt waits. Longer native quality and equivalent-qualitywholejobtime-energy remain unqualified."
cost=A/'cache33_poll10_cost_review_v1.json';write(cost,dict(decision=why,control=ref(control_readout),sustained_review=ref(review_path),CPU_tests=[ref(test),ref(observer_test)],
    poll_evidence=ref(evidence_path),worker_seconds=720,controller_seconds=780,queue_seconds=810,trainer_host_GiB=164,queue_host_GiB=176,CPU_threads=26,math_threads=2,
    GPU6_or_application_changes=False,MFU_qualified=False,training_quality_qualified=False))
paths={observer_test,H/'test_large_sft_completion_poll10.py',A/'completion_poll_sensitivity_closure_v1.json',Path(read(evidence_path)['source']['path']),archive,Path(worker.__file__),Path(reader.__file__),H/'test_large_sft_fresh_cache33_poll10.py',H/'large_sft_whole_job_energy.py',cost,test,evidence_path,control_plan,control_readout,review_path}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**plan['source_sha256'],**{str(path):ref(path)['sha256'] for path in paths}}
for path,digest in sources.items():assert ref(path)['sha256']==digest,('Unreviewed source drift',path)
plan_path=A/(label+'.plan.json');plan.update(schema='large_sft_fresh_cache33_poll10_plan_v1',job_label=label,plan_path=str(plan_path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),
    artifact_directory=str(A/label),source_sha256=sources,decision=why,poll_control_plan=ref(control_plan),poll_control_readout=ref(control_readout),completion_poll_sensitivity=ref(evidence_path))
worker.validate_plan(plan);write(plan_path,plan)
job=read(queue.DEFAULT_QUEUE/'jobs'/control_label/'job.json');job.update(label=label,source_sha256={**sources,str(plan_path):ref(plan_path)['sha256']},decision=why,
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(plan_path),'--output','{output}'])
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
began=time.monotonic()
while available()<180*2**30:
    assert time.monotonic()-began<1800,'Prepared pilot retained; original180GiB guard did not clear'
    time.sleep(60)
current=status();owners=queue.sample(queue.LAB);memory=available();free=shutil.disk_usage(A).free
assert not current['paused'] and memory>=180*2**30 and free>=16*2**30
write(A/'cache33_poll10_preflight_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),manifest=ref(manifest),plan=ref(plan_path),cost=ref(cost),queue_status=current,
    actual_owners_and_leases=owners,MemAvailable_bytes=memory,disk_free_bytes=free,ports=subprocess.check_output(['ss','-ltn'],text=True),MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,FIFO_preserved=True,preparer_PID=os.getpid())),flush=True)
D=queue.DEFAULT_QUEUE/'jobs'/label;receipt=wait(D);write(A/'cache33_poll10_GPU_completion_v1.json',dict(receipt=ref(D/'receipt.json'),queue_status=status()))
reader_code=None
if receipt['exit_code']==0:
    try:
        launch=read(D/'launch.json');inner=read(D/'worker/launch.json');summary=read(D/'worker/summary.json');assert launch['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        stop=whole.end_upper(inner,summary);delay=(stop-time.monotonic_ns())/1e9;assert delay<60
        if delay>0:time.sleep(delay+.01)
        tail=whole.snapshot(launch['uuids']);assert all(row['before_ns']>=stop for row in tail)
        write(A/'cache33_poll10_energy_tail_v1.json',dict(records=tail,job=ref(D/'job.json'),receipt=ref(D/'receipt.json'),inner_launch=ref(D/'worker/launch.json'),summary=ref(D/'worker/summary.json'),
            boot_id=launch['boot_id'],GPU_UUIDs=launch['uuids'],end_upper_ns=stop,helper=ref(H/'large_sft_whole_job_energy.py'),intervening_unrelated_work_only_widens_upper_bound=True,MFU_qualified=False))
    except Exception as error:write(A/'cache33_poll10_energy_tail_failure_v1.json',dict(error=f'{type(error).__name__}: {error}',MFU_qualified=False))
    reader_job=dict(label=reader_label,kind='cpu',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=8,timeout_seconds=180,
        command=[str(R/'benchmarks/.venv/bin/python'),str(Path(reader.__file__)),'--closed',str(D),'--output','{output}/result.json'],source_sha256={**job['source_sha256'],str(D/'receipt.json'):ref(D/'receipt.json')['sha256']},
        decision='Original18gradient/880endpoint word comparisons and all finite/Adam/memory/storage/observer/36cache checks, plus all6actual10ms observer bindings and conservative completion bounds. CPU1/8GiB/180s after GPU success; no weaker gate or new training.')
    queue.validate(reader_job);reader_manifest=A/(reader_label+'.manifest.json');write(reader_manifest,reader_job)
    queue.enqueue(queue.DEFAULT_QUEUE,reader_job);print(json.dumps(dict(reader_enqueued=True,label=reader_label)),flush=True)
    C=queue.DEFAULT_QUEUE/'jobs'/reader_label;reader_receipt=wait(C);reader_code=reader_receipt['exit_code']
    if reader_code==0:
        report=read(C/'worker/result.json');assert report['passed'] and report['all18_owned_gradient_words_exact'] and report['all880_endpoint_words_exact']
        with (A/'cache33_poll10_readout_v1.json').open('xb') as file:file.write((C/'worker/result.json').read_bytes())
    write(A/'cache33_poll10_reader_closure_v1.json',dict(receipt=ref(C/'receipt.json'),queue_status=status(),readout=ref(A/'cache33_poll10_readout_v1.json') if reader_code==0 else None))
write(A/'cache33_poll10_watcher_v1.json',dict(receipt=receipt,reader_exit_code=reader_code,MFU_qualified=False))
print(json.dumps(dict(complete=True,GPU_exit_code=receipt['exit_code'],reader_exit_code=reader_code)),flush=True)
