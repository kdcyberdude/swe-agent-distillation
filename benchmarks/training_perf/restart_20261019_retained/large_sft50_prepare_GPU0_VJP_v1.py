"""Bound one RTX5090 operation screen behind the existing FIFO evaluation."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_GPU0_VJP_probe as worker
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-GPU0-representative-VJP-20261019-v1';assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
old=read(A/'large-sft50-GPU2-VJP-20261019-v1.plan.json');control=A/'GPU24_VJP_model_readout_v1.json';proof=read(control)
assert proof['passed'] and proof['all_three_actual_updates_finite_and_identical_across_ranks']
assert (queue.DEFAULT_QUEUE/'jobs/large-sft50-GPU24-quality-seed7-20261019-v1/job.json').is_file()
remaining=proof['measured_loop_seconds']/2-proof['useful_FLOPs_per_update']/(.5*1124.1e12);assert remaining>0
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
validation=A/'GPU0_VJP_CPU_validation_v1.json';write(validation,dict(tests='3passed0.53s',original_FP64_zero_tail_and_cost_gates_unchanged=True,
    physical_execution_GPU=0,operand_capture_GPU=2,all_target_GPU0_incomings_captured=False,actual_GPU_execution=False,model_gain_proven=False))
decision='ClosedGPU24wholepilot49.601095percentremainsbelow50andforward/backwardpacketspanson5090stages0/1/5are46.3-47.2secondswhile4090stage4is47.7-48.0. Fast4090tilesdonotestablish5090costs. Cheapestboundedarchitecturescreenreusesthe19unchangedactualGPU2BF16incominganddecodedcheckpointweightpairsasrepresentativesoftwofrozenVJPgeometriesonphysicalGPU0RTX5090. TheseareexplicitlynotactualGPU0incominggradientsanddonotqualifyalltargetlayers. Noadditionalwholemodelcaptureortrainingupdates. Original3tiles64x128x32/128x128x64/128x256x64;originalnativeandcandidatefullcoordinateFP64L2.005/excess.02/0outliers/zerotestsplusall6tailprefixes. Original5x8CUDAeventtimingsandcoldJIToutsidecost. Require>=1.05aggregate,<=1.05eachfullcaseandconditional19case186packetgainminustailregressionsexceed.4244seccurrentgap;positivetailcreditzero. Thisconditionalrepresentativecostisnotmodelgain/hardwarebound. Same220worker250queue/8GiBGPU8host2CPU2math/all0-5exclusive/no6. Originalweightsneverexported;reuseretainedincomingonly. AppendFIFOafteralreadyenqueuedheldoutevaluation. CPU3inverse/domain/scope/FP64/outlier/tailcostcheckscomplete. Anyfuturemodeldispatchneedsfixedstemlayoutguardsandmatchedqualitythenendtoendperformance.'
cost=A/'GPU0_VJP_cost_review_v1.json';write(cost,dict(decision=decision,worker_seconds=220,queue_seconds=250,host_GiB=8,GPU_allocator_GiB=8,
    maximum_held_out_quality_claim=False,physical_gpu=0,representative_operands_from_gpu=2,current_gap_seconds_per_update=remaining,control=ref(control),MFU_qualified=False))
paths={archive,Path(worker.__file__),H/'test_large_sft_fresh_GPU0_VJP_probe.py',H/'restart_20261019_retained/large_sft50_watch_GPU0_VJP_v1.py',control,validation,cost}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**old['source_sha256'],**{str(path):sha(path) for path in paths}}
for path,digest in sources.items():assert sha(path)==digest,('Unreviewed source drift',path)
plan={**old,'physical_gpu':0,'tiles':[list(tile) for tile in worker.TILES],'remaining_seconds_to50':remaining,'control_readout':ref(control),
    'source_sha256':sources,'decision':decision,'representative_operand_capture_physical_gpu':2,'actual_target_GPU_inputs':False}
worker.validate_plan(plan);path=A/(label+'.plan.json');write(path,plan)
job=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=2,worker_threads=2,max_ram_gib=8,timeout_seconds=250,
    environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},max_gpu_memory_mib={str(rank):10*1024 for rank in range(6)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}'],source_sha256={**sources,str(path):sha(path)},decision=decision)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
admission=A/'GPU0_VJP_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=16*2**30 and shutil.disk_usage(A).free>=4*2**30
preflight=A/'GPU0_VJP_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),CPU_validation=ref(validation),cost_review=ref(cost),
    MFU_qualified=False,model_gain_proven=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_watch_GPU0_VJP_v1.py')],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect original retained operation receipt and reader; do not rerun successful GPU work'
