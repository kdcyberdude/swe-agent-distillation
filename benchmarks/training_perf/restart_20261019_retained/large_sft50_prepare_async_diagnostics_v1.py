"""Admit a small six-device snapshot-ordering witness before model integration."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_async_diagnostics_probe as worker
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def read(p):return json.loads(Path(p).read_text())
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-async-diagnostics-witness-20261020-v1';assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
assert read(A/'GPU24_quality_readout_v1.json')['short_heldout_endpoint_passed']
composed=read(A/'composed_VJP_readout_v1.json');assert composed['complete'] and not composed['passed']
assert read(A/'fresh_completion_readout_v2.json')['all768_real_end_event_DtoH_CPU_bounds_and_owning_devices_passed']
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='Currentbest49.601095percent/shortqualitypassstillneeds.4244secondmarginalgain. Originaldownandnewcomposedlaunchscreenspassednumericbutfailedcostshortlists;retainallfalsegatesanddonotpromotethesevariants. Existingactualprofilesmeasure~.106secondbefore/afteradapterCPUhashingperupdate;owned-gradientfiles58-100MiB/rankarewrittenafterstepclockandinsidecontinuousloopgaps. TestpreservingtheseoriginalSHA/changeandrawgradientfilecheckswhileoverlappingCPUhash/IOwithtraining. NoexpensiveGPUresidentcopies:GPU2has32MiBobservedallocatorheadroom. InsteadpreallocatetwoboundedCPU-pinnedslots;queueparameterDtoHcopiesonoriginalcurrentstreambefore/afterwrites,andownedcopybeforeitsreuse;readCPUbytesonlyafterthefinalCUDAcopyeventquerysucceedsontheowningbackgrounddevice. Backpressureandclosuremustfinishallhashes/files/slots;nooriginalcheckisdiscarded. Cheapsyntheticproofuses220smallBF16params,3delayedmutationsincludingwarmupresetandtwoslotreuse;independentCPUgoldrecomputesall36orderedparameterSHAsand18ownedgradientwordfilesacross6devices. CPUhelper5passed1.75sandgold1passed,includingevent-readorder/no-opfailure/metadata/type/fileintegrity;CPUtestsarenotCUDAproof. Originalfresh768eventDtoHproofcoversgenericAPI,butdoesnotprovebefore/afterparameterorderingandbufferreuse. Bound60worker90queue,1GiBGPU2GiBhostperrank/16GiBtotal18CPU2math/all0-5exclusive/no6;noactualSFTwork/optimizersteps/frozenmodels/performancemilestone. Tinycanarypinnedbytes112832/rank;productionmemoryandtimingnotadmitted. FutureSFTpoolrequested~2.94GiBaggregate/~4.375GiBroundedhost,noresidentGPUclones,requiresnew164GiBmodelmemoryclosurebeforepromotion. PyTorchprimarydocsrequirecompletionbeforeCPUreadsofasynchronousDtoH;freshlocalTorch2.13GPUwitnessisnecessary. AppendFIFO;quiet60sownreceiptwatcher.'
cost=A/'async_diagnostics_witness_cost_review_v1.json';write(cost,dict(decision=why,worker_seconds=60,queue_seconds=90,host_GiB=16,rank_host_GiB=2,GPU_allocator_GiB_each=1,
    CPU_threads=18,math_threads_each=2,CPU_tests='helper5passed1.75s; gold1passed afterwarmreset',historical_unique_total=1176,
    existing_generic_completion=ref(A/'fresh_completion_readout_v2.json'),rejected_composed_screen=ref(A/'composed_VJP_readout_v1.json'),
    primary_source='https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html',actual_GPU_execution=False,MFU_qualified=False))
paths={archive,Path(worker.__file__),Path(worker.diagnostics.__file__),H/'test_large_sft_async_diagnostics.py',H/'test_large_sft_async_diagnostics_probe.py',
    H/'restart_20261019_retained/large_sft50_watch_async_diagnostics_v1.py',cost,A/'GPU24_quality_readout_v1.json',A/'composed_VJP_readout_v1.json',A/'fresh_completion_readout_v2.json'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={str(path):sha(path) for path in paths}
plan=dict(mode='async_diagnostic_copy_witness',updates=0,worker_seconds=60,GPU_cap_bytes=2**30,rank_host_cap_bytes=2*2**30,
    synthetic_mutations=3,parameters=220,sleep_cycles=100000000,expected_torch_commit='cf30153c4c131c8164ee7798e5022d810682e2cb',source_sha256=sources,decision=why)
worker.validate_plan(plan);path=A/(label+'.plan.json');write(path,plan)
job=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=18,worker_threads=2,max_ram_gib=16,timeout_seconds=90,
    max_gpu_memory_mib={str(rank):3*1024 for rank in range(6)},environment={},
    command=[str(R/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6',str(Path(worker.__file__)),'--plan',str(path),'--output','{output}'],
    source_sha256={**sources,str(path):sha(path)},decision=why)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
memory=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024;disk=shutil.disk_usage(A).free
admission=A/'async_diagnostics_witness_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=memory,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and memory>=32*2**30 and disk>=2*2**30
preflight=A/'async_diagnostics_witness_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),actual_GPU_execution=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_watch_async_diagnostics_v1.py')],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect retained GPU receipt/reader; do not repeat successful GPU work'
