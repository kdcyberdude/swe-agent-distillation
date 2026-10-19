"""Append one bounded diagnostic after the closed GPU4 trial failed to improve."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_GPU2_wait_model as worker,large_sft_fresh_GPU2_wait_readout as auditor
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-GPU2-waits-20261019-v1';control_label='large-sft50-GPU4-VJP-model-20261019-v1'
control=queue.DEFAULT_QUEUE/'jobs'/control_label;control_plan=A/(control_label+'.plan.json')
proof_path=A/'GPU4_VJP_model_readout_v1.json';service=A/'GPU4_VJP_model_service_analysis_v1.json'
proof=read(proof_path);assert proof['passed'] and proof['measured_loop_MFU_percent']<50 and proof['timing_instrumented']
assert read(control/'receipt.json')['exit_code']==0
plan=read(control_plan);worker.pilot.validate_plan(plan)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
validation=A/'GPU2_wait_CPU_validation_v1.json'
write(validation,dict(new_tests='11passed1.66s; actual program-helper seam1passed10deselected1.10s',new_unique_tests=11,historical_unique_tests=1105,
    unchanged_arithmetic_and_original_finite_update_checks=True,closed_trial=ref(proof_path),service_analysis=ref(service),
    long_worker_foundation=dict(commit='76f3a2fa90a',tests='2passed0.48s',GPU_admitted=False),
    MFU_qualified=False,training_quality_qualified=False))
paths={archive,Path(worker.__file__),Path(auditor.__file__),validation,proof_path,service,control_plan,control/'job.json',control/'receipt.json',
    H/'test_large_sft_fresh_GPU2_wait_model.py',H/'restart_20261019_retained/large_sft50_watch_GPU2_wait_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**plan['source_sha256'],**{str(path):sha(path) for path in paths}}
path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan.update(job_label=label,plan_path=str(path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),artifact_directory=str(A/label),
    source_sha256=sources,GPU4_VJP_control_plan=ref(control_plan),GPU4_VJP_control_readout=ref(proof_path),
    capture_actual_GPU2_VJP_incomings=True,all_rank_CPU_request_wait_observation=True)
plan['decision']='ClosedGPU4-VJPpilot49.189117percentvsbestcache47native49.544592:unpromoted. GPU4backward32.28/32.26->31.22/31.18secondsbutGPU2secondpacketservice48.518vs47.586controlandlargerhostgaps;compute-onlyreplay49.38/50.50doesnotexplain52.61/54.47wholeupdatesorprovehardwarebound. Before/afterhashplusoptimizerchecks~.13seconds/updatecannotaccountforrequiredgain. CheaperexistingCPU/GPUspananalysiscannotseparateupstreamcomputefromactualrequestwaits;actualGPU2incomingwordsnotretained. OneboundeddiagnostickeepsclosedGPU4tile/cache47/v3/globalbatch/masks/AVG6/clip/Adam/sourceandresourcecapsunchanged. ReusequalifiedrelayRequestwrapperonall6ranks:onlytwoCPUmonotonictimestampsperoriginalwait,nosync/eventaddition,norequest/lifetime/orderchanges. Capture19GPU2actualfull1024rowincomingstensorsonceafterunchangednativeTorchresultinresetwarmuponly:layers0-8gate/upandglobalQ5,~0.77GiBdisk,nofrozenweights. Capturerestoredclosedbeforeallmeasuredvisits. CandidateMMselectionremainsGPU4only;noGPU2arithmeticchangeorpreclaimednumericqualification. Instrumentedtimingexcludedfrompromotion. Original720worker780controller810queue/164host/22and28combinedGPUplus32MiBmargin/26CPU2math/all0-5exclusive/no6. CPU11newchecksplusclosedreaderhelpercheckpassed;2newlongfoundationchecksnotGPUadmission. ActualcapturedGPU2FP64willdecideanylaterdispatch. No600secondorqualitycostadmissionyet. AppendexistingFIFOandwatchownreceiptquietly60seconds.'
worker.validate_plan(plan);write(path,plan)
job=read(control/'job.json');job.update(label=label,decision=plan['decision'],source_sha256={**sources,str(path):sha(path)})
job['command']=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}']
queue.validate(job);write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
admission=A/'GPU2_wait_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,
    actual_owners_and_leases=owners,MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=180*2**30 and shutil.disk_usage(A).free>=16*2**30
preflight=A/'GPU2_wait_preflight_v1.json';write(preflight,dict(manifest=ref(manifest),plan=ref(path),admission=ref(admission),CPU_validation=ref(validation),
    timing_excluded_from_promotion=True,MFU_qualified=False,training_quality_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),running=status['running'],pending=status['pending'],FIFO_preserved=True)))
