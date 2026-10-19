"""Admit original full-coordinate FP64/cost checks of seven actual down inputs."""
import hashlib,json,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_GPU4_down_probe as worker
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-GPU4-down-VJP-20261019-v1';assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
producer=queue.DEFAULT_QUEUE/'jobs/large-sft50-GPU4-down-capture-20261019-v1';source_plan=A/(producer.name+'.plan.json')
capture=A/'GPU4_down_capture_readout_v1.json';proof=read(capture);control=A/'GPU24_VJP_model_readout_v1.json';previous=read(control)
assert read(producer/'receipt.json')['exit_code']==0 and proof['passed'] and proof['timing_excluded_from_speed_promotion']
assert proof['all_actual_update_and_lifetime_checks_retained'] and len(proof['actual_GPU4_down_VJP_inputs'])==7
remaining=previous['measured_loop_seconds']/2-previous['useful_FLOPs_per_update']/(.5*1124.1e12);assert remaining>0
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='Closedunchanged-arithmeticcaptureprovides7actualGPU4downVJPfull1024rowincomingmatricesfromlayers41-47andalloriginalfinite/replica/lifetimechecks. Currenttwo-cardpilot49.601095percentandshortcommon-nativeheldoutpassareseparate;RTX5090same-shapetileswereallslowerandrejected. DowngeometryK5376/N21504wasnotcoveredbygate/upqualification. Reuseoriginal3tilefullcoordinateFP64native/candidateL2.005/representationexcess.02/0outliers/zeroandall6naturaltailprefixchecksontheiractualrepresentedBF16incomingandsameoriginalcheckpointweights. NoFP16/TF32/scalingornewweights. Original5x8CUDAeventcost,warmJIToutsidecost,>=1.05aggregate,<=1.05eachfullcase,and186packetgainminustailregressionsmustexceed.4244secondgap;positivetailgainreceivesnocredit. Prefixvaluesarerepresentative,notactualtailcaptures. Same220worker250queue8GiBGPU8host2CPU2math/all0-5exclusive/no6/0trainingupdates;3CPUinverse/newgeometry/FP64-tailguardtestspassed. Fixed-shapegateupcostcannotqualifythisdifferentgeometry. NooperationMFU/modelgain/hardwareboundclaim. AppendFIFOandwatchownreceiptat60seconds.'
cost=A/'GPU4_down_operation_cost_review_v1.json';write(cost,dict(decision=why,worker_seconds=220,queue_seconds=250,host_GiB=8,GPU_allocator_GiB=8,
    CPU_tests='3passed0.45s',actual_input_capture=ref(capture),remaining_seconds_per_update=remaining,MFU_qualified=False,model_gain_proven=False))
paths={archive,Path(worker.__file__),H/'test_large_sft_fresh_GPU4_down_probe.py',cost,capture,control,source_plan,producer/'job.json',producer/'receipt.json',producer/'worker/rank4.result.json'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**read(source_plan)['source_sha256'],**{str(path):sha(path) for path in paths}}
for path,digest in sources.items():assert sha(path)==digest,('Unreviewed source drift',path)
plan=dict(physical_gpu=4,worker_seconds=220,GPU_cap_bytes=8*2**30,host_bound_GiB=8,updates=0,policy=worker.POLICY,
    tiles=[list(tile) for tile in worker.TILES],tail_prefix_rows=list(worker.TAILS),minimum_speedup=1.05,maximum_single_case_cost_ratio=1.05,
    remaining_seconds_to50=remaining,control_readout=ref(control),case_report=ref(producer/'worker/rank4.result.json'),source_sha256=sources,decision=why)
worker.validate_plan(plan);path=A/(label+'.plan.json');write(path,plan)
job=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=2,worker_threads=2,max_ram_gib=8,timeout_seconds=250,
    environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},max_gpu_memory_mib={str(rank):10*1024 for rank in range(6)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}'],source_sha256={**sources,str(path):sha(path)},decision=why)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024;disk=shutil.disk_usage(A).free
admission=A/'GPU4_down_operation_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=available,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=16*2**30 and disk>=4*2**30
preflight=A/'GPU4_down_operation_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),MFU_qualified=False,model_gain_proven=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
D=queue.DEFAULT_QUEUE/'jobs'/label
while not (D/'receipt.json').is_file():time.sleep(60)
receipt=read(D/'receipt.json');code=None
if receipt['exit_code']==0 and receipt['reason']=='completed':
    with (A/'GPU4_down_operation_reader_v1.log').open('x') as file:
        run=subprocess.run(['uv','run','--no-project','--python','/home/kd/anaconda3/bin/python','python',str(Path(worker.__file__)),
            '--mode','readout','--closed',str(D),'--output',str(A/'GPU4_down_operation_readout_v1.json')],cwd=R,stdout=file,stderr=subprocess.STDOUT,timeout=120)
    code=run.returncode
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
write(A/'GPU4_down_operation_completion_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners))
write(A/'GPU4_down_operation_watcher_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),receipt=receipt,reader_exit_code=code))
print(json.dumps(dict(complete=True,GPU_exit_code=receipt['exit_code'],reader_exit_code=code)),flush=True)
