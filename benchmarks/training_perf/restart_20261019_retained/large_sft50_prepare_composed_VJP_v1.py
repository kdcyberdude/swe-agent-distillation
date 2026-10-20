"""Bound a marginal GPU4 VJP launch screen on retained actual operands."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_VJP_composed_probe as worker
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-GPU4-composed-VJP-20261020-v1';assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
gateup=queue.DEFAULT_QUEUE/'jobs/large-sft50-fresh-global47-20261019-v1';down=queue.DEFAULT_QUEUE/'jobs/large-sft50-GPU4-down-capture-20261019-v2'
control=A/'GPU24_VJP_model_readout_v1.json';previous=read(control);downproof=A/'GPU4_down_operation_readout_v2.json'
assert previous['passed'] and previous['all_three_actual_updates_finite_and_identical_across_ranks']
assert read(A/'GPU24_quality_readout_v1.json')['short_heldout_endpoint_passed']
assert read(A/'fresh_global47_readout_v3.json')['passed'] and read(A/'GPU4_down_capture_readout_v2.json')['passed']
component=read(downproof);assert component['complete'] and component['native_FP64_and_zero_all_passed'] and not component['passed']
assert all(row['all_full_and_tail_FP64_and_zero_passed'] for row in component['tiles']) and component['tiles'][0]['conditional_gain_after_tail_penalties']>0
remaining=previous['measured_loop_seconds']/2-previous['useful_FLOPs_per_update']/(.5*1124.1e12);assert remaining>0
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='Bestclosedtwo-cardpilot49.601095percentmisses50by.424423764s/updateandshortnativeheldoutpasses. AllRTX5090tileswereslowerandrejected. SevenactualGPU4downcasespassalloriginalfull/tailFP64/zerogates;original64tile1.11618xbutonly.22417sconditionalgain,sooldstandaloneshortlistremainsfalseandnorepeatedfullmodelyet. TargetGPU4remainingGEMMmarginwith4fixedlaunches:original64x128x32w4s3controland64x128x32/64x256x32/128x128x32allw4s4. SourcepreservestheexactexistingBF16input/outputFP32accumulatorgroupedM8kernel;onlyblock/stageparametersvary. Reuse16actualretainedgate/up/globalQand7actualdownincoming/checkpointweightpairs;noadditionalmodelcaptureorfrozenexports. Currentbaselinealreadyusesoriginal64on16andTorchon7:countonlymarginalgainagainstit,neverrecountoldTorchspeedups. NativeTorchandcurrentcontrolbothgetoriginalfullcoordinateFP64L2.005/excess.02/0outliers/zeroandall6tailprefixchecks;allcandidatecallsuseidenticalrepresentedinputs/incoming/weights/reference. Original5x8CUDAeventcost,warmJIToutsidecost. Chooseonefixedlaunchperweightgeometry;requireeachfullcasecostratio<=1.05,whole>=1.05aggregateand186fullpacketmarginalgainminustailregressions>.4244seconds. Positivetailgainreceivesnocreditpergeometry. Prefixvaluesarerepresentative,notactualtailcapture. CPU8domain/currentbaseline/marginalcomposition/zero/outlier/tail/regressionchecksand2unchanged-kernel-launchcheckscomplete. Budget300worker330queue8GiBGPU8host2CPU2math,physicalGPU4only/all0-5exclusive/no6/0updates. Cheaperold3tilesdidnotclosethegap;3targetednewlaunchesareboundedbymeasuredshapesandprimaryTritondocumentation,notunboundedautotuning. NooperationMFU/critical-path/hardwareboundclaim. AppendFIFO;quiet60sownterminalwatcher.'
cost=A/'composed_VJP_cost_review_v1.json';write(cost,dict(decision=why,worker_seconds=300,queue_seconds=330,host_GiB=8,GPU_allocator_GiB=8,CPU_threads=2,math_threads=2,
    current_control=ref(control),prior_down_cost_failure_retained=ref(downproof),remaining_seconds_per_update=remaining,
    CPU_tests='composed8passed0.32s; launch2passed0.89s',new_composed_unique_tests=8,historical_unique_total=1170,MFU_qualified=False,model_gain_proven=False))
reports=[dict(report=ref(gateup/'worker/rank4.result.json'),field='actual_GPU4_VJP_inputs'),
    dict(report=ref(down/'worker/rank4.result.json'),field='actual_GPU4_down_VJP_inputs')]
paths={archive,Path(worker.__file__),H/'test_large_sft_fresh_VJP_composed_probe.py',H/'test_large_sft_fresh_VJP_launch_configs.py',
    H/'restart_20261019_retained/large_sft50_watch_composed_VJP_v1.py',cost,control,downproof,A/'GPU24_quality_readout_v1.json',
    A/'fresh_global47_readout_v3.json',A/'GPU4_down_capture_readout_v2.json',gateup/'job.json',gateup/'receipt.json',down/'job.json',down/'receipt.json',
    gateup/'worker/rank4.result.json',down/'worker/rank4.result.json',H/'research/sft31_w4_input_vjp_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={str(path):sha(path) for path in paths}
plan=dict(physical_gpu=4,worker_seconds=300,GPU_cap_bytes=8*2**30,host_bound_GiB=8,updates=0,policy=worker.POLICY,
    configs={key:list(value) for key,value in worker.launches.CONFIGS.items()},tail_prefix_rows=list(worker.TAILS),minimum_speedup=1.05,maximum_single_case_cost_ratio=1.05,
    remaining_seconds_to50=remaining,control_readout=ref(control),case_reports=reports,prior_down_cost_failure=ref(downproof),source_sha256=sources,decision=why)
worker.validate_plan(plan);path=A/(label+'.plan.json');write(path,plan)
job=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=2,worker_threads=2,max_ram_gib=8,timeout_seconds=330,
    environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},max_gpu_memory_mib={str(rank):10*1024 for rank in range(6)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}'],source_sha256={**sources,str(path):sha(path)},decision=why)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024;disk=shutil.disk_usage(A).free
admission=A/'composed_VJP_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=available,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=16*2**30 and disk>=4*2**30
preflight=A/'composed_VJP_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),MFU_qualified=False,model_gain_proven=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_watch_composed_VJP_v1.py')],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect original operation receipt/reader; do not repeat successful GPU work'
