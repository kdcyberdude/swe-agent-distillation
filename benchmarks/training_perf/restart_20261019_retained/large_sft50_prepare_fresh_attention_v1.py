"""Append the original fixed global FP64 gates on a closed actual warm capture."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_attention_qualification as worker
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,data):
    with p.open('x') as file:file.write(json.dumps(data,indent=2,allow_nan=False)+'\n')
label='large-sft50-fresh-attention-20261019-v1';capture_label='large-sft50-fresh-global41-20261019-v1'
capture_job=queue.DEFAULT_QUEUE/'jobs'/capture_label;capture_plan=A/(capture_label+'.plan.json')
model_path=A/'fresh_global41_readout_v1.json';model=read(model_path)
assert model['passed'] and model['all18_owned_gradient_payloads_exact'] and model['canonical_endpoint_tensors_exact']==880
manifest,geometry,_,_=worker.probe.metadata.load_capture(capture_job,47)
assert geometry==(None,32212,4)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
producer=read(capture_job/'worker/rank4.result.json')['fresh_global47_attention_capture']
validation=A/'fresh_attention_qualification_CPU_validation_v1.json'
write(validation,dict(controller_reader_tests='4passed0.96s',metadata_probe_tests='5passed1.48s',
    historical_unique_tests=1081,actual_closed_capture=producer,original_FP64_policy=worker.probe.metadata.oracle.PREDECLARED_POLICY,
    full_case_metadata_headers_and_source_lineage_verified=True,arithmetic_qualified=False,MFU_qualified=False))
paths={archive,Path(worker.__file__),Path(worker.probe.__file__),model_path,validation,capture_plan,
    capture_job/'job.json',capture_job/'launch.json',capture_job/'receipt.json',capture_job/'worker/summary.json',
    capture_job/'worker/rank4.result.json',Path(producer['path']),
    H/'test_large_sft_fresh_attention_qualification.py',H/'test_large_sft_fresh_attention_probe.py',
    H/'restart_20261019_retained/large_sft50_watch_fresh_attention_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**read(capture_plan)['source_sha256'],**{str(path):sha(path) for path in paths}}
for name,digest in sources.items():assert sha(name)==digest,('Unreviewed pinned-source drift',name)
decision='Freshglobal41actualmodelclosed49.0882percent,all18ownedgradientsand880canonicalstatesexactagainstretained49.5446control;noMFUpromotion. Itproducedactualglobal47Doc2seed7resetwarmupBF16QKV/gOandselectedY/gQ/gK/gVwithforward/replayQwordsexact,originalnativeframemethodsrestoredbeforemeasurement,source/fixture/header/closedqueuejoinsverified. Rebuildmissingglobalarithmeticqualification:originalsingleBF16highPDSfulloperation/token-frameall32headwordsandzeroincomingplusfixedFP64KVgroups0/3alllegalkeys/contributingrows;alsoevaluateactualmodelsamplesagainstsamereference. OriginalrelativeL2 .01Y/.02gradients,representationexcess .25,zero significantoutliers/zero-rowleakageunchanged. GPU2then5sequentialfreshprocesses,original240sworker/12GiBGPU/12GiBhosteach;controller520s/queue550s/2CPU2math/all0-5exclusive/no6/0SFTupdates. CPU5metadata/probeguards+4controller/readerguardspassed. Oneboundedtwo-architectureoperationproofneededbeforelongquality/sustainedqualification;CPUcannotestablishactualFP64accuracy. Nofrozenweights/rawoperandduplicates;retainrequiredoperationcontrols. AppendFIFO,quiet60sownreceiptwatcher.'
stage_plans=[]
for card in (2,5):
    child=dict(mode='operation_only',updates=0,layer=47,physical_gpu=card,worker_seconds=240,GPU_cap_bytes=12*2**30,
        host_cap_bytes=12*2**30,original_FP64_policy=worker.probe.metadata.oracle.PREDECLARED_POLICY,
        additional_FP64_KV_groups=[3],zero_incoming=True,source_sha256=sources,
        diagnostic_job=str(capture_job),capture_source=manifest['lineage']['capture_source'])
    worker.probe.validate_plan(child);path=A/f'{label}.gpu{card}.plan.json';write(path,child);stage_plans.append(ref(path))
controller_sources={**sources,**{row['path']:row['sha256'] for row in stage_plans}}
plan=dict(worker_seconds=520,devices=[2,5],host_bound_GiB=12,updates=0,stage_plans=stage_plans,source_sha256=controller_sources,decision=decision)
worker.validate_plan(plan);plan_path=A/(label+'.plan.json');write(plan_path,plan)
job=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=2,worker_threads=2,max_ram_gib=12,timeout_seconds=550,
    environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},max_gpu_memory_mib={str(i):13*1024 for i in range(6)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--mode','controller','--plan',str(plan_path),'--output','{output}'],
    source_sha256={**controller_sources,str(plan_path):sha(plan_path)},decision=decision)
queue.validate(job);manifest_path=A/(label+'.manifest.json');write(manifest_path,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
boundary=A/'fresh_attention_admission_v1.json';write(boundary,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,
    actual_owners_and_leases=owners,MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,
    ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=20*2**30 and shutil.disk_usage(A).free>=16*2**30
preflight=A/'fresh_attention_preflight_v1.json';write(preflight,dict(manifest=ref(manifest_path),plan=ref(plan_path),admission=ref(boundary),
    CPU_validation=ref(validation),actual_capture=producer,source_count=len(controller_sources),arithmetic_qualified=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),running=status['running'],pending=status['pending'],FIFO_preserved=True)))
