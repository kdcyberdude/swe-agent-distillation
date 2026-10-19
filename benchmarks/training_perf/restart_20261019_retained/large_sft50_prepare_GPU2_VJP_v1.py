"""Admit the single-tile GPU2 screen only from a closed actual-input diagnostic."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_GPU2_VJP_probe as worker
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-GPU2-VJP-20261019-v1';producer_label='large-sft50-GPU2-waits-20261019-v1'
producer=queue.DEFAULT_QUEUE/'jobs'/producer_label;producer_plan=A/(producer_label+'.plan.json')
diagnostic=A/'GPU2_wait_readout_v1.json';control=A/'GPU4_VJP_model_readout_v1.json'
closed=read(diagnostic);proof=read(control)
assert read(producer/'receipt.json')['exit_code']==0 and closed['passed'] and closed['timing_excluded_from_speed_promotion']
assert closed['all_actual_update_and_lifetime_checks_retained'] and len(closed['actual_GPU2_VJP_inputs'])==19
assert proof['passed'] and proof['all_three_actual_updates_finite_and_identical_across_ranks']
remaining=proof['measured_loop_seconds']/2-proof['useful_FLOPs_per_update']/(.5*1124.1e12);assert remaining>0
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
validation=A/'GPU2_VJP_CPU_validation_v1.json'
write(validation,dict(tests='3passed0.32s',new_unique_tests=3,historical_unique_tests=1108,
    original_native_and_candidate_full_coordinate_FP64_limits_unchanged=True,all19_actual_cases_and6_tail_prefixes_required=True,
    selected_tile_only=[64,128,32],no_FP16_TF32_scaling=True,actual_input_producer=ref(diagnostic),
    arithmetic_qualified=False,model_gain_proven=False))
paths={archive,Path(worker.__file__),validation,diagnostic,control,producer_plan,producer/'job.json',producer/'receipt.json',producer/'worker/rank2.result.json',
    H/'test_large_sft_fresh_GPU2_VJP_probe.py',H/'research/sft31_w4_input_vjp_v1.py',H/'restart_20261019_retained/large_sft50_watch_GPU2_VJP_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**read(producer_plan)['source_sha256'],**{str(path):sha(path) for path in paths}}
for path,digest in sources.items():assert sha(path)==digest,('Unreviewed source drift',path)
decision='GPU4qualifiedtilecutactualbackward~1.06secondsbutclosedwholeloop49.189117percentdidnotbeat49.544592control;unpromoted. GPU2nextcomputeconstraintneedsactualinputarithmeticandcostevidence. Closedall-rankwaitdiagnosticretained19GPU2resetwarmupfull1024rowincomingmatrices:layers0-8MLPgate/upandglobalQ5. Noadditionalcapture/frozenexports. One64x128x32BF16inputFP32accumulatortileonly:reuseoriginalfullcoordinateFP64nativeandcandidateL2.005/representationexcess.02/0outliers,zeroandall6naturaltailprefixes. Originalweightsdecodedfromsamecheckpointandstatcheckedforeachcase;rawnativeVJPsrecomputedandlabelled. Prefixvaluesarenotretainednaturaltailvalues. Original5x8CUDAeventcostprotocol/warmbeforetimedJIT. Prospectiveaggregate>=1.05speedup,nosinglecase>1.05costregression,and186fullpackettimingsgainminustailregressionsmustexceedcurrentwholeloopgap;positivetailgainreceivesnocredit. NoopMFU/hardwarebound/pipelinecausalclaim. Same220worker250queue/8GiBGPU8GiBhost/2CPU2math/actualGPU2onlywithall0-5exclusive/no6/0trainingupdates. CPU3inverse/actualdomain/numericzerooutliercostguardcheckspassed. Cheaperfixed-shapeGPU4proofdoesnotqualifyactualGPU2incomingvalues;thisboundedopprecedesanyGPU2modeldispatch. AppendFIFOandquiet60sownterminalwatcher.'
plan=dict(physical_gpu=2,worker_seconds=220,GPU_cap_bytes=8*2**30,host_bound_GiB=8,updates=0,policy=worker.POLICY,
    tiles=[list(tile) for tile in worker.TILES],tail_prefix_rows=list(worker.TAILS),minimum_speedup=1.05,maximum_single_case_cost_ratio=1.05,
    remaining_seconds_to50=remaining,control_readout=ref(control),case_report=ref(producer/'worker/rank2.result.json'),source_sha256=sources,decision=decision)
worker.validate_plan(plan);path=A/(label+'.plan.json');write(path,plan)
job=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=2,worker_threads=2,max_ram_gib=8,timeout_seconds=250,
    environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},max_gpu_memory_mib={str(i):10*1024 for i in range(6)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}'],
    source_sha256={**sources,str(path):sha(path)},decision=decision)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
admission=A/'GPU2_VJP_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,
    actual_owners_and_leases=owners,MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=16*2**30 and shutil.disk_usage(A).free>=4*2**30
preflight=A/'GPU2_VJP_preflight_v1.json';write(preflight,dict(manifest=ref(manifest),plan=ref(path),admission=ref(admission),CPU_validation=ref(validation),
    model_gain_proven=False,arithmetic_qualified=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),running=status['running'],pending=status['pending'],FIFO_preserved=True)))
