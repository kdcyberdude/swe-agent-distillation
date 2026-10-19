"""Append a bounded fresh event/host-copy witness to the existing FIFO."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_completion_bounds_probe as worker,large_sft_fresh_completion_readout as reader
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-fresh-completion-20261019-v1';assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='Retainedpre-recoveryCUDAcompletionproofwasdeleted;CPUtestsandoldstatuscannotestablishcurrenteventandpinnedhost-copysemantics. Reuseunchangedoriginalboundedprobe:128realqueuedend-eventsperdeviceafter20Msleepanddevicefill/pinnedDtoHwitness,queryonbackgroundowningdevice,CPUupperafterqueryandhostread,allthreadsclosed;6ranks768witnesses. Original3alternatingcontrol/observed4620event1Msleepcostpasseswith128eventwarmupmeasureonlysyntheticobserveroverheadandoriginaloperationbytes. NoactualSFTwork,MFUcredit,modeloverheadortrainingqualityclaim. Sameoriginal60secondworker/1GiBGPU/2GiBhostperrank;90secondqueue16GiBhost18CPU2math,all0-5exclusive/no6. NoIPC/scheduledservicechanges,frozenexportormodelcheckpointload. Newclosedreader9CPUidentity/timestamp/host/thread/cap/integritycheckspassed. CheapestfreshGPUprerequisiteforlaterhonestcommon600measurement. AppendFIFOafterexistingqualityandmatrixscreens;quiet60secondownreceiptwatcher. Actualmodelobservercoverageandthroughputstillrequiretheproposedbestfullmodelrun.'
cost=A/'fresh_completion_cost_review_v1.json';write(cost,dict(decision=why,worker_seconds=60,queue_seconds=90,host_GiB=16,rank_host_GiB=2,GPU_allocator_GiB_each=1,
    CPU_threads=18,math_threads_each=2,CPU_reader_tests='9passed0.17s',functional_events_all6=768,actual_GPU_execution=False,native_SFT_work_executed=False,MFU_qualified=False))
paths={archive,Path(worker.__file__),Path(reader.__file__),cost,H/'test_large_sft_fresh_completion_readout.py',H/'test_large_sft_completion_bounds_probe.py',
    H/'restart_20261019_retained/large_sft50_watch_completion_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={str(path):sha(path) for path in paths}
plan=dict(mode='CUDA_completion_bounds',updates=0,worker_seconds=60,GPU_cap_bytes=2**30,rank_host_cap_bytes=2*2**30,functional_events=128,timing_events=4620,
    measured_passes_per_arm=3,functional_sleep_cycles=20000000,timing_sleep_cycles=1000000,expected_torch_commit='cf30153c4c131c8164ee7798e5022d810682e2cb',source_sha256=sources,decision=why)
worker.validate_plan(plan);path=A/(label+'.plan.json');write(path,plan)
job=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=18,worker_threads=2,max_ram_gib=16,timeout_seconds=90,
    max_gpu_memory_mib={str(rank):3*1024 for rank in range(6)},environment={},
    command=[str(R/'benchmarks/.venv/bin/python'),'-m','torch.distributed.run','--standalone','--nproc-per-node=6',str(Path(worker.__file__)),
        '--plan',str(path),'--output','{output}'],source_sha256={**sources,str(path):sha(path)},decision=why)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024;disk=shutil.disk_usage(A).free
admission=A/'fresh_completion_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=available,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=32*2**30 and disk>=2*2**30
preflight=A/'fresh_completion_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),actual_GPU_execution=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_watch_completion_v1.py')],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect original receipt and reader; do not repeat successful GPU work'
