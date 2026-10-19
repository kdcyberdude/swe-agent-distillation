"""Append the bounded whole-loop trial only after actual GPU4 FP64/tail gates."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_GPU4_VJP_model as worker,large_sft_fresh_GPU4_VJP_readout as auditor
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,data):
    with p.open('x') as file:file.write(json.dumps(data,indent=2,allow_nan=False)+'\n')
label='large-sft50-GPU4-VJP-model-20261019-v1';control_label='large-sft50-fresh-global47-20261019-v1'
control=queue.DEFAULT_QUEUE/'jobs'/control_label;control_plan=A/(control_label+'.plan.json');proof_path=A/'fresh_global47_readout_v3.json'
operation=A/'fresh_VJP_readout_v1.json';attention=A/'fresh_attention_readout_v2.json'
worker.qualified_operation(ref(operation));proof=read(proof_path);assert proof['passed'] and proof['measured_loop_MFU_percent']<50
plan=read(control_plan);sources=plan['source_sha256'];drift=[]
reviewed={str(H/'large_sft_fresh_global47_readout.py'),str(H/'test_large_sft_fresh_global47_readout.py')}
for name,digest in sources.items():
    current=sha(name)
    if current!=digest:
        assert name in reviewed,('Unreviewed control source drift',name)
        drift.append(dict(path=name,control_sha256=digest,current_sha256=current))
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
validation=A/'GPU4_VJP_model_CPU_validation_v1.json'
write(validation,dict(tests='6passed1.26s',new_unique_tests=6,historical_unique_tests=1092,reviewed_source_drift=drift,
    actual_frozen_VJP_operation=ref(operation),fresh_global_attention_operation=ref(attention),
    native_bitwise_differences_diagnostic_only=True,within_run_replica_equality_still_mandatory=True,
    all_original_update_finite_and_state_changed_checks_retained=True,model_gain_or_quality_not_qualified=True))
paths={archive,Path(worker.__file__),Path(auditor.__file__),operation,attention,validation,proof_path,control_plan,
    control/'job.json',control/'receipt.json',H/'test_large_sft_fresh_GPU4_VJP_model.py',
    H/'restart_20261019_retained/large_sft50_watch_GPU4_VJP_model_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**sources,**{str(path):sha(path) for path in paths},**{name:sha(name) for name in reviewed}}
path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan.update(job_label=label,plan_path=str(path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),artifact_directory=str(A/label),
    source_sha256=sources,selective_fast_VJP=True,capture_actual_GPU4_VJP_incomings=False,
    fresh_cache47_control_plan=ref(control_plan),fresh_cache47_control_readout=ref(proof_path),
    GPU4_frozen_VJP_operation=ref(operation),GPU4_frozen_VJP_tile=list(worker.TILE),
    fresh_global_attention_operation=ref(attention),profile_runtime_diagnostics=True)
plan['decision']='Bestcache47/v3/nativeTorchVJPloop49.544592percentneeds0.485094s/updatefor50. ActualGPU4sixteencaptured1024rowVJPsandall6tailprefixespassedfullcoordinateFP64/zero(.005L2/.02representationexcess/0outliers)forbothnativeand64x128x32BF16inputFP32accumulatortile;23.349percentaggregateMMspeedup,worstcase.822costratio,conditionalfullpacketgain1.133494s,taildelta+0.01388sreceivesnocredit. Other128tilesnotshortlisted;gatesunchanged. Actualglobal47Doc2fixedFP64/fulltokenwords/zero/actualmodelsamplespassedon4090and5090. Onewholemodel2updatefit/costscreenneededbecauseMMtimingsdonotprovepipelinegain. DispatchonlyGPU4,16qualifiedstems,1024or6testedtailrows,originalBF16/FP32/contiguouslayouts;allothercallsTorch. Originalv3weightdecode/cache47/31caches/rootprogram/globalbatch/masks/AVG6/clip/Adamretained. NumericalchangeusesuserapprovedfixedFP64andmatchedheldoutseeds;nativegrad/statebitdifferencesdiagnostic,withinrunreplicas/finitegrads/adapters/Adammoments/actualupdatesmandatory. Noadditionalincomingexports;norecapture/frozenweights. Measureoriginalperupdatebefore/afterSHAandoptimizer-validationCPUspanswiththreepassivemonotonicintervals;alloriginalchecksstillrun,spansincludeGPUwaits. Instrumentedshortscreenisnotasustainedmilestone. Original720worker780controller810queue/164host/22and28combinedGPUplus32MiBquota/all0-5exclusive/no6/26CPU2math. Sameallocationoutputs,short-livedGPU4kernelmetadatafitsobserved2.428GiBheadroombutactualpeaksunproven. CPU6dispatch/lifetime/source/diagnostic/reader/proofguardcheckspassed. AppendFIFO,quiet60sownreceiptwatcher;nosustained/qualityclaim.'
worker.validate_plan(plan);write(path,plan)
job=read(control/'job.json');job.update(label=label,decision=plan['decision'],source_sha256={**sources,str(path):sha(path)})
job['command']=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}']
queue.validate(job);write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
admission=A/'GPU4_VJP_model_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,
    actual_owners_and_leases=owners,MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=180*2**30 and shutil.disk_usage(A).free>=16*2**30
preflight=A/'GPU4_VJP_model_preflight_v1.json';write(preflight,dict(manifest=ref(manifest),plan=ref(path),admission=ref(admission),
    CPU_validation=ref(validation),native_bitwise_equality_is_quality_gate=False,model_gain_proven=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),running=status['running'],pending=status['pending'],FIFO_preserved=True)))
