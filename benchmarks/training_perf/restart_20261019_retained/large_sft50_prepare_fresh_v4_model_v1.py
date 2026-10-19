"""Append an unchanged-bound whole-model trial after actual v4 word/cost passes."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_weight_v4_model as worker,large_sft_fresh_weight_v4_model_readout as auditor
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,d):
    with p.open('x') as f:f.write(json.dumps(d,indent=2,allow_nan=False)+'\n')
control_label='large-sft50-fresh-global47-20261019-v1';label='large-sft50-fresh-v4-model-20261019-v1'
control=queue.DEFAULT_QUEUE/'jobs'/control_label;control_plan=A/(control_label+'.plan.json')
proof_path=A/'fresh_global47_readout_v3.json';proof=read(proof_path);operation=A/'fresh_weight_v4_readout_v1.json'
assert proof['passed'] and proof['all18_owned_gradient_payloads_exact'] and proof['canonical_endpoint_tensors_exact']==880
worker.check_operation(ref(operation))
plan=read(control_plan);source_pins=plan['source_sha256'];drift=[]
reviewed={str(H/'large_sft_fresh_global47_readout.py'),str(H/'test_large_sft_fresh_global47_readout.py')}
for name,digest in source_pins.items():
    current=sha(name)
    if current!=digest:
        assert name in reviewed,('Unreviewed control source drift',name)
        drift.append(dict(path=name,control_sha256=digest,current_sha256=current))
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as f:f.write(Path(__file__).read_bytes())
validation=A/'fresh_v4_model_CPU_validation_v1.json'
write(validation,dict(tests='3passed0.31s;aftercheck_operationrenameandclosed-readerwrapper2passed1deselected0.30s',
    new_unique_tests=3,historical_unique_tests=1059,all410_K_widths=ref(A/'fresh_weight_v4_checkpoint_shapes_v1.json'),
    reviewed_reader_repair=ref(A/'fresh_global47_reader_repair_v3.json'),reviewed_source_drift=drift,
    GPU_model_admitted=False,MFU_qualified=False))
paths={archive,Path(worker.__file__),Path(auditor.__file__),proof_path,operation,validation,control_plan,
    control/'job.json',control/'receipt.json',A/'fresh_global47_service_analysis_v1.json',
    H/'test_large_sft_fresh_weight_v4_model.py',H/'restart_20261019_retained/large_sft50_watch_fresh_v4_model_v1.py'}
op=read(operation)
paths.update(Path(op[key]['path']) for key in ('job','result'))
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        p=Path(name).absolute()
        if p.is_file() and p.suffix=='.py' and p.is_relative_to(R) and not p.is_relative_to(R/'benchmarks/.venv'):paths.add(p)
source_pins={**source_pins,**{str(p):sha(p) for p in paths},**{name:sha(name) for name in reviewed}}
plan_path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan.update(job_label=label,plan_path=str(plan_path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),
    artifact_directory=str(A/label),source_sha256=source_pins,fresh_v4_decode_operation=ref(operation),
    fresh_cache47_control_plan=ref(control_plan),fresh_cache47_control_readout=ref(proof_path))
plan['decision']='Freshcache47loop49.544592percent/53.259251sneeds0.485094s/updatefor50. V4same-runwordcanary8/8passedall65536BF16scales/all16nibbles/groupedQKV/offsets/actualcheckpointgate20/globalQ17on4090and5090;all4prospectivev4/currentv3costratios<=.95passed(actual.889-.909). CPU24tiles196608coordinatesexact/all410inputKdivisible128;3modelCPUchecksplus2targetedafterrenamepassed. Trialonlyactualprepared-weightdecode64x32->64x128;nativeTorchVJPs/nativeownership/AVG6/clip/Adam/fixedprogram/cache47/31cachesunchanged. Originalv3failedrawcostreceiptandFalsegatepreserved,separatev4current-relativegateTrue. Cheaperoperationtimingcannotqualifyfull-loopasync/memoryfit/gain. Oneoriginalbounded2-updatemodeltrialreuses18ownedgradientand880canonicalstatecontrolsandrequiresallbytesexact;warm-only16incomingcapture/no frozenweights/no measuredcapture. Unchanged720worker780controller810queue164GiBhost22/28GiBcombinedGPUplus32MiBmargin/all0-5exclusive/no6/26CPU2math. Nogate/capraises. Nosustained/globalFP64/qualityclaim. AppendFIFO;quiet60sownreceiptwatcher.'
worker.validate_plan(plan);write(plan_path,plan)
job=read(control/'job.json');job.update(label=label,decision=plan['decision'],source_sha256={**source_pins,str(plan_path):sha(plan_path)})
job['command']=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(plan_path),'--output','{output}']
queue.validate(job);write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
boundary=A/'fresh_v4_model_admission_v1.json';write(boundary,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,
    actual_owners_and_leases=owners,MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,
    ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=180*2**30 and shutil.disk_usage(A).free>=16*2**30
preflight=A/'fresh_v4_model_preflight_v1.json';write(preflight,dict(manifest=ref(manifest),plan=ref(plan_path),admission=ref(boundary),
    CPU_validation=ref(validation),control=ref(proof_path),v4_operation=ref(operation),source_count=len(source_pins),
    model_memory_admitted=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),running=status['running'],pending=status['pending'],FIFO_preserved=True)))
