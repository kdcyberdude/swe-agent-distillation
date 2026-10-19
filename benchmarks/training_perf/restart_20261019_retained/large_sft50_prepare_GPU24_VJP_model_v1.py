"""Append the bounded two-card model trial after both actual-input FP64 screens."""
import hashlib,json,os,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_GPU24_VJP_model as worker,large_sft_fresh_GPU24_VJP_readout as auditor
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def available():return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
label='large-sft50-GPU24-VJP-model-20261019-v1';control_label='large-sft50-GPU4-VJP-model-20261019-v1'
control=queue.DEFAULT_QUEUE/'jobs'/control_label;control_plan=A/(control_label+'.plan.json')
control_readout=A/'GPU4_VJP_model_readout_v1.json';operation=A/'GPU2_VJP_readout_v1.json';diagnostic=A/'GPU2_wait_readout_v1.json'
assert (queue.DEFAULT_QUEUE/'jobs/large-sft50-fresh-native-quality-seed7-20261019-v1/job.json').is_file()
proof=worker.qualified_operation(ref(operation));assert proof['passed'] and proof['tiles'][0]['shortlisted']
old=read(control_readout);assert old['passed'] and old['measured_loop_MFU_percent']<50
plan=read(control_plan);worker.parent.validate_plan(plan)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
validation=A/'GPU24_VJP_model_CPU_validation_v1.json'
write(validation,dict(tests='5passed0.40s',new_unique_tests=5,historical_unique_tests=1128,
    independently_qualified_GPU2_operation=ref(operation),qualified_GPU4_operation=plan['GPU4_frozen_VJP_operation'],
    actual_GPU2_input_and_wait_diagnostic=ref(diagnostic),actual_descriptor_CPU_component=ref(A/'actual_descriptor_validation_CPU_component_v1.json'),
    original_weight_lifetimes_optimizer_finite_checks_and_owned_gradient_diagnostics_retained=True,
    no_repeated_incoming_capture_or_request_wait_wrappers=True,native_bitwise_differences_diagnostic_only=True,
    whole_model_gain_proven=False,training_quality_qualified=False))
paths={archive,Path(worker.__file__),Path(auditor.__file__),validation,operation,diagnostic,control_readout,control_plan,
    control/'job.json',control/'receipt.json',Path(proof['job']['path']),Path(proof['result']['path']),
    R/'benchmarks/resum_training.py',Path(plan['checkpoint_identity']['path']).parent/'config.json',
    H/'test_large_sft_fresh_GPU24_VJP_model.py',H/'restart_20261019_retained/large_sft50_watch_GPU24_VJP_model_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**plan['source_sha256'],**{str(path):sha(path) for path in paths}}
for path,digest in sources.items():assert sha(path)==digest,('Unreviewed source drift',path)
path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan.update(schema='large_sft_fresh_GPU24_VJP_model_plan_v1',job_label=label,plan_path=str(path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),
    artifact_directory=str(A/label),source_sha256=sources,GPU4_VJP_control_plan=ref(control_plan),GPU4_VJP_control_readout=ref(control_readout),GPU2_frozen_VJP_operation=ref(operation))
plan['decision']='GPU4-onlytilepassedfixedFP64butwholeloop49.189117percentdidnotbeatcache47native49.544592. Closedall-rankwaitdiagnosticretained19actualGPU2full1024rowincomingcasesandalloriginalfinite/replica/lifecyclechecks;instrumented48.104445percentisnotpromoted. ActualGPU2nativeandcandidatefullcoordinatesandall6tailprefixespassedoriginalFP64 .005L2/.02representationexcess/0outliers/zero;selected64x128x32BF16inputFP32accumulatortile1.234545x,worstfullcase.8152costratio,conditionalfullpacketgain1.337896s,positive.016671stailgainreceivesnocredit. IndependentGPU4sixteencasesqualifythesametile. Cheapestnextwholemodeltrialenablesonlythe19GPU2plus16GPU4fixedstems,1024or6qualifiedtailrowsandoriginalcontiguouslayouts;allothercallsTorch. Samecache47/v3preparedweights/rootstride3/31losslesscaches/program/GlooCPUbytecopy/quantization/rank32/globalbatch6/masks/AVG6/clip1/Adam1e-5. Noextracaptureorall-rankwaitwrapper. Alloriginalbefore/afterSHA,finiteadapters/gradients/Adammoments,actualupdates,ownedgradientdiagnosticfilesandreplicatedendpointchecksretained;nativebitdifferencesdiagnosticonly. CPU-onlyRawOwner.validatecomponent~.1125s/averagepassdoesnotexplainthewholegap;donotremoveitschecks. Instrumentedshortscreenisnot600second/qualitypromotion. Original720worker780controller810queue/164host/22and28combinedGPUplus32MiBmargin/26CPU2math/all0-5exclusive/no6. CPU5domain/lifetime/proof/source/recipe/readercheckspassed;actualnewGPU2kernelmemory/costgainunproven. AppendFIFOafterexistingjobsandnativequalitycontrol;quiet60sownterminalwatcher,nohardwareboundclaim/frozenweights.'
worker.validate_plan(plan);write(path,plan)
job=read(control/'job.json');job.update(label=label,decision=plan['decision'],source_sha256={**sources,str(path):sha(path)})
job['command']=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}']
queue.validate(job);write(manifest,job)
began=time.monotonic()
print(json.dumps(dict(preparer_PID=os.getpid(),label=label,MemAvailable_guard_GiB=180,poll_seconds=60)),flush=True)
while available()<180*2**30:
    assert time.monotonic()-began<1800,'Prepared model retained;180GiB admission guard did not clear within1800seconds'
    time.sleep(60)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
memory=available();disk=shutil.disk_usage(A).free
admission=A/'GPU24_VJP_model_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,
    actual_owners_and_leases=owners,MemAvailable_bytes=memory,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and memory>=180*2**30 and disk>=16*2**30
preflight=A/'GPU24_VJP_model_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),CPU_validation=ref(validation),
    independently_qualified_GPU2_and_GPU4_operations=True,whole_model_gain_proven=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),running=status['running'],pending=status['pending'],FIFO_preserved=True)))
