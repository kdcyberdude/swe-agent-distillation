"""Admit unchanged two-card SFT arithmetic with all diagnostics overlapped."""
import hashlib,json,os,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_async_diagnostic_model as worker,large_sft_fresh_async_diagnostic_readout as auditor
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def read(p):return json.loads(Path(p).read_text())
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def available():return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
label='large-sft50-async-diagnostics-model-20261020-v1';control_label='large-sft50-GPU24-VJP-model-20261019-v1'
assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
control=queue.DEFAULT_QUEUE/'jobs'/control_label;control_plan=A/(control_label+'.plan.json');control_readout=A/'GPU24_VJP_model_readout_v1.json'
plan=read(control_plan);worker.pilot.validate_plan(plan)
for path,digest in plan['source_sha256'].items():assert sha(path)==digest,('Unreviewed original-source drift',path)
witness=A/'async_diagnostics_witness_readout_v1.json';proof=read(witness)
assert proof['passed'] and proof['all6_current_stream_snapshots_event_reads_SHA_and_files_verified']
assert read(A/'GPU24_quality_readout_v1.json')['short_heldout_endpoint_passed']
assert not read(A/'composed_VJP_readout_v1.json')['passed']
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='Closedtwo-cardcontrol49.6010948485percentneeds.4244237642secondperupdatefor50. NewcomposedGEMMsettingsfailedcostscreenandarenotintegrated. Keepalltrainingkernels/objective/cache47/schedule/LoRArank32/quantization/globalbatch6/2027targets/nativeAVG6/clip1/Adam1e-5unchanged. Originalfiniteadapter/allAdammoments/actualstepchecksremaininthetrainingthread. Preserveall3before-and-aftercanonicaladapterSHA/changechecksandall18originalrawowned-gradientfiles. QueuepinnedDtoHsnapshotsontheoriginalcurrentstreamatthesamebefore/afterAdamandowned-bufferpoints;singleowning-devicebackgroundworkerreadsonlyafterfinalcopyeventandfinishesallhashes/filesbeforesuccessfulclosure. Twohostslotsperrankwithbackpressure;noGPUresidentclones. ExistingactualCPUprofilesmeasure~.106secondperupdatehashingandfileexportoccursincontinuous-loopgaps;cheaperAPIproofcannotestablishmodeltimingormemory. Freshall6GPUwitnessverifiedall36SHAs/18gradientwordfilesincludingwarmreset/reuseindependentlyonactualTorch2.13. Requestednewpinnedpool~2.94GiBaggregate/~4.375GiBroundedversusoriginal152.98GiBpeakand164GiBcap;actualnewmemory/timingstillunproven. Preserve720worker780controller810queue/164host/26CPU2mathandoriginal22/28GiBGPUcapsplus32MiBmargin/all0-5exclusive/no6. Alloriginalfinite/replica/endpoint/lifecyclechecksrequired;deferredclosuretimestampincludedforwholejobcost. CPUmodel4passed1.10sandvariable-layout/pointerguard1passed.90s;historicalunique1181notafreshrerunsuite. Thisisshortscreenonly,not600secondorcounters/energy/longerseedsqualification. AppendFIFOandquiet60sownreceiptwatcher;nofrozenmodelartifacts.'
cost=A/'async_model_cost_review_v1.json'
write(cost,dict(decision=why,worker_seconds=720,controller_seconds=780,queue_seconds=810,host_GiB=164,CPU_threads=26,math_threads=2,
    original_model_control=ref(control_readout),all6_snapshot_witness=ref(witness),short_quality=ref(A/'GPU24_quality_readout_v1.json'),
    rejected_composed_launches=ref(A/'composed_VJP_readout_v1.json'),CPU_tests='model4passed1.10s; variable-layout1passed0.90s',historical_unique_tests=1181,
    requested_additional_pinned_GiB_estimate=2.94,rounded_pinned_GiB_estimate=4.375,GPU_resident_snapshots=False,
    training_arithmetic_changed=False,all_original_diagnostics_retained=True,actual_model_memory_and_cost_qualified=False,MFU_qualified=False))
paths={archive,Path(worker.__file__),Path(worker.diagnostics.__file__),Path(auditor.__file__),cost,control_plan,control_readout,
    control/'job.json',control/'receipt.json',witness,Path(proof['job']['path']),
    H/'test_large_sft_fresh_async_diagnostic_model.py',H/'test_large_sft_async_diagnostics_variable_bytes.py',
    H/'restart_20261019_retained/large_sft50_watch_async_model_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**plan['source_sha256'],**{str(path):sha(path) for path in paths}}
path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan.update(schema='large_sft_fresh_async_diagnostic_plan_v1',job_label=label,plan_path=str(path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),
    artifact_directory=str(A/label),source_sha256=sources,decision=why,async_control_plan=ref(control_plan),async_control_readout=ref(control_readout),
    async_diagnostic_witness=ref(witness),async_diagnostic_policy='two_pinned_slots_current_stream_events_all_SHA_and_owned_files_required')
worker.validate_plan(plan);write(path,plan)
job=read(control/'job.json');job.update(label=label,decision=why,source_sha256={**sources,str(path):sha(path)})
job['command']=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}']
queue.validate(job);write(manifest,job)
began=time.monotonic();print(json.dumps(dict(preparer_PID=os.getpid(),label=label,MemAvailable_guard_GiB=180,poll_seconds=60)),flush=True)
while available()<180*2**30:
    assert time.monotonic()-began<1800,'Prepared model retained;180GiB admission guard did not clear within1800seconds'
    time.sleep(60)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
memory=available();disk=shutil.disk_usage(A).free
admission=A/'async_model_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=memory,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and memory>=180*2**30 and disk>=16*2**30
preflight=A/'async_model_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),
    original_arithmetic_unchanged=True,all_diagnostics_retained=True,actual_model_memory_and_cost_qualified=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_watch_async_model_v1.py')],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect retained GPU receipt/reader; do not repeat successful GPU work'
