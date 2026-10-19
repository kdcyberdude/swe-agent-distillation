import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_global47_model as worker,large_sft_fresh_global47_readout as auditor
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,d):
    with p.open('x') as f:f.write(json.dumps(d,indent=2,allow_nan=False)+'\n')
control_label='large-sft50-fresh-model-20261019-v2';label='large-sft50-fresh-global47-20261019-v1'
control=queue.DEFAULT_QUEUE/'jobs'/control_label;control_plan=A/(control_label+'.plan.json')
proof_path=A/'fresh_model_readout_v2.json';proof=read(proof_path)
assert proof['passed'] and proof['full_model_memory_admitted_for_this_short_run'] and proof['measured_loop_MFU_percent']==48.86806593271188
plan=read(control_plan);source_pins=plan['source_sha256']
for name,digest in source_pins.items():assert sha(name)==digest,('Unreviewed control source drift',name)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as f:f.write(Path(__file__).read_bytes())
compiled,cases=worker.parent.parent.parent.parent.programs(plan);stage=compiled['gpus'].index(4);case=cases[stage]
rank4=read(control/'worker/rank4.result.json');headroom=rank4['effective_allocator_cap_bytes']-rank4['peak_Torch_reserved_plus_external_bytes']
def host_bytes(indices):
    return case['host_slots']*1024*2*sum(sum(w for _,w in worker.placement.roots.host_fields(41,index,index in indices)) for index in range(41,48))
old_host=host_bytes(worker.parent.parent.parent.GPU_MLP);new_host=host_bytes(worker.GPU_MLP);assert old_host==new_host
values=1024*48384;minimum=values*3//2+values//128*4;maximum=values*2+values//128*4
persistent=case['host_slots']*(maximum-minimum)
transient=3*(maximum+values*2+2*(values//128*4))
growth=persistent+transient+32*2**20;assert growth<headroom
memory_path=A/'fresh_global47_memory_review_v1.json';write(memory_path,dict(control_plan=ref(control_plan),host_pool_bytes_unchanged=True,
    physical_host_bytes=old_host,host_slots=case['host_slots'],contexts=case['contexts'],observed_GPU4_headroom_bytes=headroom,
    original_combined_GPU4_cap_bytes=22*2**30,codec_min_record_bytes=minimum,codec_max_record_bytes=maximum,
    persistent_growth_bytes=persistent,three_context_encoded_decoded_scratch_allowance_bytes=transient,
    prospective_growth_bytes=growth,actual_candidate_memory_admitted=False,
    scope='Prospective bookkeeping: FWD46 store precedes47; BWD47 retires before46, so swapped47 live blocks do not exceed removed46 at semantic packet boundaries. Native128word integer codec minimum1.53125N/maximum2.03125N bytes bounds same-block growth by0.5N. Add3 full encoded+decoded+map-scratch records and32MiB margin. Allocator/asynchronous peaks still need the actual unchanged22GiB cap; this is not a measured fit or gain.'))
paths={archive,Path(worker.__file__),Path(auditor.__file__),proof_path,memory_path,control_plan,control/'job.json',control/'receipt.json',
    A/'fresh_model_service_analysis_v2.json',H/'test_large_sft_fresh_global47_model.py',H/'test_large_sft_fresh_global47_readout.py',H/'test_large_sft_global47_cache.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        p=Path(name).absolute()
        if p.is_file() and p.suffix=='.py' and p.is_relative_to(R) and not p.is_relative_to(R/'benchmarks/.venv'):paths.add(p)
source_pins={**source_pins,**{str(p):sha(p) for p in paths}}
plan_path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan.update(job_label=label,plan_path=str(plan_path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),artifact_directory=str(A/label),
    source_sha256=source_pins,token_GPU_MLP=list(worker.GPU_MLP),fresh_control_plan=ref(control_plan),fresh_control_readout=ref(proof_path),
    cache_swap_memory_review=ref(memory_path),capture_actual_GPU4_VJP_incomings=True)
plan['decision']='Freshwholeloop48.8681percent/53.9051supdate,need~1.22sfor50. All4608actualpacketsaudited;GPU4backward33.44-33.78s/currentstage49.70-50.00sdominatesconditionalfixedcomputeDAGpath. Testoneexistingintegerlosslesscache46->47swapwithsame31cachecount/samehostbytes/samefixedprogram/samemath/nativeTorchVJPs. ActualGPU4headroom2.232GiB;prospectiveboundedcodec-growth+3recordscratchfits,actualallocatorfitunknown. CPU9existingconstructor/restoration/provider/hostpayloadchecksplus4newworkerand2readercheckspassed. Existingoldstageancestryinputsretired;integratedactualfullmodel2updatesreuses18retainedowned-gradientcontrolsandcanonical880adapterAdam tensors, requiresallbytesexactbeforeacceptingcost. CheaperCPUcannotqualifyasyncVMM/root/cachefit orcomplete-looptradeoff;oneboundedmodeltrialnecessary. Capture16actualGPU4gate/up/globalQincomingsduringresetwarmuponlyforpossiblefixedFP64GEMMsuccessor;nofrozenweights/no capturein2measuredupdates. Keepfailedstandalonedecodecostreceipt. Original720worker780controller810queue/164GiBhost/22and28GiBcombinedGPU+32MiBmargin/all0-5exclusive/no6/26CPU2math. Nocapraises/noquality/sustainedMFUclaim. AppendFIFO;quiet60sreceiptwatcherandadmissioncompletionchecks.'
worker.validate_plan(plan);write(plan_path,plan)
job=read(control/'job.json');job.update(label=label,decision=plan['decision'],source_sha256={**source_pins,str(plan_path):sha(plan_path)})
job['command']=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(plan_path),'--output','{output}']
queue.validate(job);write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
boundary=A/'fresh_global47_admission_v1.json';write(boundary,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=180*2**30 and shutil.disk_usage(A).free>=16*2**30
preflight=A/'fresh_global47_preflight_v1.json';write(preflight,dict(manifest=ref(manifest),plan=ref(plan_path),admission=ref(boundary),
    memory_review=ref(memory_path),control=ref(proof_path),new_unique_pytest_cases=6,historical_unique_pytest_aggregate=1051,
    CPU_results=['12passed1failed0.46s(9reused+3new)','failedstubfixed1passed3deselected0.29s','2readerpassed'],
    source_count=len(source_pins),model_memory_admitted=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),prospective_growth_GiB=growth/2**30,observed_headroom_GiB=headroom/2**30,
    running=status['running'],pending=status['pending'],FIFO_preserved=True)))
