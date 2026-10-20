"""Fresh bounded native embedding-row proof before GPU2 memory reuse."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_frozen_embedding_rows_probe as worker,large_sft_fresh_embedding_rows_readout as reader
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-fresh-GPU2-embedding-rows-20261020-v1';assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
control=queue.DEFAULT_QUEUE/'jobs/large-sft50-GPU2-current-kernel-profile-20261020-v1';old=read(control/'job.json')
path=old['command'][old['command'].index('--plan')+1];assert sha(path)==old['source_sha256'][path];previous=read(path)
proof=A/'GPU2_kernel_profile_readout_v1.json';closed=read(proof);assert closed['passed'] and closed['instrumented_kernel_trace_closed'] and closed['profile_excluded_from_performance_promotion']
parity=A/'GPU2_kernel_profile_CPU_closure_v1.json';assert read(parity)['all18_owned_gradient_tensor_words_equal'] and read(parity)['all880_endpoint_tensor_words_equal']
trace=A/'GPU2_ordered_Marlin_trace_v3.json';timing=read(trace);assert timing['Marlin_logical_calls']==8640 and timing['Marlin_bulk_and_tail_kernels']==8910
assert len(timing['independent_CPU_dispatch_witnesses'])==8
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='CurrentGPU2traceclosedalloriginalmodelchecksandall18gradients/880statewordsareexacttocontrol. Kernel44.31s/copy9.69s/union45.59sshowsmostcopyoverlaps;2.81msnativegroupedgate-upplusunknownD2Hcriticalitydoesnotjustifyrecompute. PostlastGEMMenvelope.591sissmallerthan1.899sgap,sopost-Adamguardbatchingalonecannotcloseitandnoneisadmitted. ExistingGPU2keepsfull262144x5376frozeninputtablewhile6fixeddocumentsuse4531IDs. Unchangedmaintainedhelpercanretainexactselectedrowsandint64mapping,verifyall24358656scaledBF16wordswiththeactualnativefactoryoperationandrequireactualCUDArequested-bytedecreaseequalfreedbytes. About2.58GiBmayenableadditionalGPUactivationcache/hostlookaheadwithoutchangingmath. CurrentGPU2peakallocated21405594112bytes/reserved23236444160plus352321536externalKV;reserved+externalis22GiBminus32MiB,soactualfitisNOTadmitted. 40maxlivecachepacketsthroughsourcepinnedactualschedule;futureextrarecordmemoryandfragmentationmustbeseparatelyqualified. Cheapestmissingproofis120worker150queue8GiBGPU8host2CPU2math,physical2only/all0-5exclusive/no6,0updates/noSFTcredit/noexports. Usescurrentcheckpointstat/headerandfreshnatural6fixture;unchangedCPUhelper3passed.91splusnewreader2passed.19s. GPU5fullheadandmodelmemory/performanceNOTprovenbycomponent. Reusehelper/probeunchanged,pinactualfactorydependenciesfromclosedmodel;olddeletedembeddingreceiptisnotreused. Keepmodels/data/strictcounterguard/FIFO/unrelatedservicesunchanged.'
cost=A/'fresh_embedding_rows_cost_review_v1.json';write(cost,dict(decision=why,control_readout=ref(proof),exact_endpoint=ref(parity),actual_Marlin_cost=ref(trace),
    worker_seconds=120,queue_seconds=150,GPU_GiB=8,host_GiB=8,CPU_threads=2,math_threads=2,CPU_tests='unchangedhelper3passed0.91s;reader2passed0.19s',
    historical_unique_CPU_tests=1226,MFU_qualified=False,actual_model_memory_qualified=False))
paths={archive,Path(worker.__file__),Path(reader.__file__),cost,proof,parity,trace,Path(previous['inputs']),
    H/'test_large_sft_frozen_embedding_rows.py',H/'test_large_sft_fresh_embedding_rows_readout.py',H/'restart_20261019_retained/large_sft50_watch_embedding_rows_v1.py'}
# The probe imports its actual factory lazily. Preserve that closed-model
# Python import chain, without copying old run payloads or frozen weights.
for name,digest in old['source_sha256'].items():
    p=Path(name)
    if p.suffix=='.py':assert sha(p)==digest,('Factory/source drift',name);paths.add(p)
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        p=Path(name).absolute()
        if p.is_file() and p.suffix=='.py' and p.is_relative_to(R) and not p.is_relative_to(R/'benchmarks/.venv'):paths.add(p)
for name in ('config.json','generation_config.json'):
    p=Path(previous['checkpoint_identity']['path']).parent/name
    if p.is_file():paths.add(p)
sources={str(p):sha(p) for p in paths}
plan=dict(physical_gpu=2,GPU_GiB=8,host_GiB=8,worker_seconds=120,GPU_UUIDs=[queue.UUIDS[index] for index in range(6)],
    checkpoint_identity=previous['checkpoint_identity'],inputs=previous['inputs'],source_sha256=sources,decision=why)
worker.diagnostics.verify_checkpoint(plan['checkpoint_identity']);assert len(worker.rows.tokens(read(plan['inputs'])['examples']))==4531
path=A/(label+'.plan.json');write(path,plan)
job=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=2,worker_threads=2,max_ram_gib=8,timeout_seconds=150,
    environment={'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'},max_gpu_memory_mib={str(rank):10*1024 for rank in range(6)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}'],source_sha256={**sources,str(path):sha(path)},decision=why)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024;disk=shutil.disk_usage(A).free
admission=A/'fresh_embedding_rows_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=available,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=16*2**30 and disk>=4*2**30
preflight=A/'fresh_embedding_rows_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),MFU_qualified=False,actual_model_memory_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_watch_embedding_rows_v1.py')],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect retained component/reader failure; do not repeat successful GPU work'
