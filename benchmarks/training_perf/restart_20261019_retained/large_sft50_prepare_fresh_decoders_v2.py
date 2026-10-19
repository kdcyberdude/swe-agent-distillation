"""Prepare fresh decoder proofs only after the restarted forward screen passes."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_local_range_qualification as worker
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,d):
    with p.open('x') as f:f.write(json.dumps(d,indent=2,allow_nan=False)+'\n')
operation_path=A/'local_range_fresh_restart_operation_readout_v2.json';operation=read(operation_path)
assert operation['complete'] and operation['complete_physical_GPUs']==[3,0]
assert operation['all_tested_centered_full_range_words_exact'] and operation['all_tested_ring_visits_and_no_timed_compilation_passed']
assert all(c['complete_ring_wall_speedup']>=.95 for c in operation['cases'])
previous=read(A/'large-sft50-local-range-fresh-restart-20261019-v2.plan.json')
for p,d in previous['source_sha256'].items():assert sha(p)==d,p
label='large-sft50-local-range-fresh-decoders-20261019-v1';D=queue.DEFAULT_QUEUE/'jobs'/label
archived=A/'research_sources'/Path(__file__).name
with archived.open('xb') as f:f.write(Path(__file__).read_bytes())
paths=[Path(worker.__file__),H/'test_large_sft_local_range_qualification.py',H/'large_sft_local_range_qualification_readout.py',archived,operation_path]
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        p=Path(name).absolute()
        if p.is_file() and p.suffix=='.py' and p.is_relative_to(R) and not p.is_relative_to(R/'benchmarks/.venv'):paths.append(p)
sources={**previous['source_sha256'],**{str(p):sha(p) for p in paths}}
expected=dict(document0='e6ec2387bbe39a48e8cff767d754c065c4e31050ed22918e16e62f3f1b740e5a',
 document1='9e4f4383287220b548810f46c6e4404f519bc81922d7d8a918003b529b72f2c4')
decision='RestartedLOCALFWDfreshactualQKVscreenpassedbotharchitectures; nextcheapestproof iscanonical3localdecoders/shared40slots/rolling3visits/twopasses. FullcenteredFWD+originalVJPcontrol vsrangeFWD; unchangedcheckpointall60scalars/nonzeroLoRAB. RebuildoriginalrepresentedinputsonceGPU2andrequireoriginalexpectedhashes, GPU5wordchecksthensymlinksGPU2inputs. Require768packetand144LoRAcomparisons acrosscards, nativeQKVdebug/resets/generations/rootreads/codec/ownerandcallbackclosure. Freshcontrols/firstfailurespreserved, nofrozenmodelweightsexports ortrainingupdates. Original22/28GiBTorchcaps64GiBhost/26CPU2math; twofreshprocesses/240seconds each,520controller550queue/all0-5exclusive/no6/FIFO. Stopfirstfailure. Noactualwire/model/MFU/qualityadmission; actualwireprogramwaitsforfreshschedulecosts.'
children=[]
for card in (2,5):
    p=A/(label+f'-gpu{card}.plan.json')
    child=dict(physical_gpu=card,inputs=previous['inputs'],checkpoint_identity=previous['checkpoint_identity'],
      expected_checkpoint_layer_scalar_sha256=previous['expected_checkpoint_layer_scalar_sha256'],source_sha256=sources,
      expected_represented_input_sha256=expected,document_fixture_indices=[2,1],document_tokens=[32212,32101],
      logical_document_fixture_indices=[2,1,2],shared_host_slots=40,local_range_forward_operation=ref(operation_path),decision=decision)
    if card==2:child['rebuild_retired_inputs']=True
    else:child['retained_represented_inputs']={name:dict(path=str(D/'worker/gpu2'/name),sha256=expected[key])
        for name,key in [('represented_inputs.safetensors','document0'),('represented_document1_inputs.safetensors','document1')]}
    write(p,child);children.append(ref(p))
plan_path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan=dict(mode='decoder_only',worker_seconds=520,stage_plans=children,source_sha256=sources,decision=decision)
write(plan_path,plan)
job=dict(label=label,kind='performance',gpus=list(range(6)),cpu_threads=26,worker_threads=2,max_ram_gib=64,timeout_seconds=550,
 environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8','PYTORCH_ALLOC_CONF':'pinned_max_round_threshold_mb:256'},
 max_gpu_memory_mib={str(i):(24000 if i==2 else 31000 if i==5 else 10000) for i in range(6)},
 command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(plan_path),'--output','{output}'],
 source_sha256={**sources,str(plan_path):sha(plan_path),**{c['path']:c['sha256'] for c in children}},decision=decision)
queue.validate(job);write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True))
available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
boundary=A/'local_range_fresh_decoders_admission_v1.json'
write(boundary,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=queue.sample(queue.LAB),
 MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=80*2**30 and shutil.disk_usage(A).free>=8*2**30
preflight=A/'local_range_fresh_decoders_preflight_v1.json'
write(preflight,dict(plan=ref(plan_path),manifest=ref(manifest),admission=ref(boundary),operation=ref(operation_path),
 original_input_hashes_required=expected,new_unique_controller_CPU_checks=2,affected_controller_checks='3passed0.31s',model_admitted=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)))
