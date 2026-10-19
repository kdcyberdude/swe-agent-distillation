"""Append the second fixed global-cache trial after closed v4 MFU stayed below50."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_global41_model as worker,large_sft_fresh_global41_readout as auditor
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,d):
    with p.open('x') as file:file.write(json.dumps(d,indent=2,allow_nan=False)+'\n')

control_label='large-sft50-fresh-global47-20261019-v1';label='large-sft50-fresh-global41-20261019-v1'
control=queue.DEFAULT_QUEUE/'jobs'/control_label;control_plan=A/(control_label+'.plan.json')
proof_path=A/'fresh_global47_readout_v3.json';proof=read(proof_path)
v4_path=A/'fresh_v4_model_readout_v1.json';v4=read(v4_path)
assert proof['passed'] and v4['passed'] and proof['measured_loop_MFU_percent']<50 and v4['measured_loop_MFU_percent']<50
assert v4['all18_owned_gradient_payloads_exact'] and v4['canonical_endpoint_tensors_exact']==880
plan=read(control_plan);source_pins=plan['source_sha256'];drift=[]
reviewed={str(H/'large_sft_fresh_global47_readout.py'),str(H/'test_large_sft_fresh_global47_readout.py')}
for name,digest in source_pins.items():
    current=sha(name)
    if current!=digest:
        assert name in reviewed,('Unreviewed control source drift',name)
        drift.append(dict(path=name,control_sha256=digest,current_sha256=current))
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
compiled,cases=worker.parent.parent.parent.parent.parent.programs(plan)
case=cases[compiled['gpus'].index(4)];slots=case['host_slots'];rank4=read(control/'worker/rank4.result.json')
headroom=rank4['effective_allocator_cap_bytes']-rank4['peak_Torch_reserved_plus_external_bytes']
width=lambda indices:sum(sum(w for _,w in worker.placement.roots.host_fields(41,index,index in indices)) for index in range(41,48))
old_host=slots*1024*2*width(worker.parent.GPU_MLP);new_host=slots*1024*2*width(worker.GPU_MLP)
assert old_host==new_host
values=1024*48384;minimum=values*3//2+values//128*4;maximum=values*2+values//128*4
growth=slots*(maximum-minimum)+3*(maximum+values*2+2*(values//128*4))+64*2**20
summary=read(control/'worker/summary.json');host_peak=summary['peak_trainer_rss_bytes'];host_allowance=6*2**30
assert growth<headroom and host_peak+host_allowance<164*2**30
memory_path=A/'fresh_global41_memory_review_v1.json'
write(memory_path,dict(control_plan=ref(control_plan),host_pool_bytes_unchanged=True,physical_host_bytes=old_host,host_slots=slots,
    observed_GPU4_headroom_bytes=headroom,prospective_growth_bytes=growth,observed_host_peak_bytes=host_peak,
    capture_host_allowance_bytes=host_allowance,full_capture_operand_bytes=2*32212*512*(32+4+4+32),
    original_combined_GPU4_cap_bytes=22*2**30,original_host_cap_bytes=164*2**30,actual_candidate_memory_admitted=False,
    scope='Prospective bookkeeping only: swapped41 begins before42 and retires after42; allow3 whole records plus worst-case same-block codec-growth across35slots,64MiB for allocator/sample scratch. Host fields exchange identicalgate/up/down widths;6GiB permits2.212GiB capturedCPU operands plus three largest-size CPU scratch buffers and metadata. Actual asynchronous allocator/RSS peaks still require original22/28GPU and164host caps.'))
validation=A/'fresh_global41_CPU_validation_v1.json'
write(validation,dict(cache_tests='3passed0.30s',model_reader_tests='5passed1.10s',capture_tests='4passed1.68s+1passed4deselected2.45s',
    FP64_metadata_probe_tests='5passed1.48s',new_unique_cache_model_tests=8,historical_unique_tests=1077,
    reviewed_source_drift=drift,control_reader_repair=ref(A/'fresh_global47_reader_repair_v3.json'),
    v4_model_trial_closed=ref(v4_path),conditional_second_cache_precondition_satisfied=True,
    global_FP64_proven=False,model_memory_admitted=False,MFU_qualified=False))
paths={archive,Path(worker.__file__),Path(auditor.__file__),proof_path,v4_path,memory_path,validation,control_plan,
    control/'job.json',control/'receipt.json',A/'fresh_global47_service_analysis_v1.json',A/'fresh_v4_model_service_analysis_v1.json',
    H/'test_large_sft_global41_cache.py',H/'test_large_sft_fresh_global41_model.py',H/'test_large_sft_fresh_attention_capture.py',
    H/'large_sft_fresh_attention_probe.py',H/'test_large_sft_fresh_attention_probe.py',
    H/'restart_20261019_retained/large_sft50_watch_fresh_global41_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
source_pins={**source_pins,**{str(path):sha(path) for path in paths},**{name:sha(name) for name in reviewed}}
plan_path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan.update(job_label=label,plan_path=str(plan_path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),artifact_directory=str(A/label),
    source_sha256=source_pins,token_GPU_MLP=list(worker.GPU_MLP),fresh_cache47_control_plan=ref(control_plan),
    fresh_cache47_control_readout=ref(proof_path),fresh_global41_memory_review=ref(memory_path),capture_actual_global47_attention=True,
    fresh_v4_trial_readout=ref(v4_path))
plan['decision']='Closedv4fullmodel49.474897percentversuscache47/v3best49.544592;all18gradients/880canonicalstatesexactbutnocomplete-loopgain,retainv4unpromoted. Conditionalnextcachetrialnowneeded:swap42->global41,retain47and31total,hostbytesexactlyunchanged. Integercodec/root/nativeTorchVJP/oldv3decoder/AVG6/clip/Adam/fixedprogramunchanged. CPU3cacheconstructor/provider/host/restorationand5worker/readerchecksplus5warmcaptureand5metadata/FP64sourceguardcheckspassed. ControlGPU4headroom2.428GiB;prospectivecodec+3record+64MiBscratchgrowth1.437GiBfits;actualasyncfitunknown. Captureactualglobal47Doc2QKV/gOandselectedY/gQ/gK/gVsamplesonlyinresetwarmup;nativeframemethodsrestoredbeforeoriginalcollectorready/barrier/timestamps. ReuseoriginalfixedFP64tolerancesandgroups0/3later,noarithmeticadmissionnow. Fulloperands2.212GiB,6GiBhostscratchallowancefitsoldRSSplus164GiBcap;nofrozenweightsexported. Oneoriginalbounded2updatemodeltrialreuses18ownedgradientand880canonicalstatecontrols;allbytesexactmandatory. Original720worker780controller810queue/164host/22and28combinedGPUplus32MiBquota margin/all0-5exclusive/no6/26CPU2math. CPUcannotqualifyactualroot41cacheasyncallocator/modelcostoractualFP64inputs;integratedtrialneeded. Preserveallfailures/unchangedcaps. Nosustainedorqualityclaim. AppendFIFO,quiet60sownreceiptwatcher.'
worker.validate_plan(plan);write(plan_path,plan)
job=read(control/'job.json');job.update(label=label,decision=plan['decision'],source_sha256={**source_pins,str(plan_path):sha(plan_path)})
job['command']=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(plan_path),'--output','{output}']
queue.validate(job);write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
boundary=A/'fresh_global41_admission_v1.json';write(boundary,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,
    actual_owners_and_leases=owners,MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,
    ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=180*2**30 and shutil.disk_usage(A).free>=16*2**30
preflight=A/'fresh_global41_preflight_v1.json';write(preflight,dict(manifest=ref(manifest),plan=ref(plan_path),admission=ref(boundary),
    CPU_validation=ref(validation),memory_review=ref(memory_path),source_count=len(source_pins),model_memory_admitted=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),prospective_GPU_growth_GiB=growth/2**30,
    observed_GPU4_headroom_GiB=headroom/2**30,running=status['running'],pending=status['pending'],FIFO_preserved=True)))
