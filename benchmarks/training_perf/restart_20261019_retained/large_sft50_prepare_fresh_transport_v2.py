import ast,hashlib,importlib.metadata,inspect,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_program as compiler,large_sft_fresh_transport_probe as worker,large_sft_token_useful_work as accounting
from benchmarks.training_perf import large_sft_host_relay_wire as relay,large_sft_expandable_NCCL_canary as allocator
import torch,torch.distributed as dist
from cuda.bindings import driver
assert not torch.cuda.is_initialized()
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,d):
    with p.open('x') as f:f.write(json.dumps(d,indent=2,allow_nan=False)+'\n')
label='large-sft50-fresh-transport-20261019-v1';plan_path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
assert not plan_path.exists() and not manifest.exists()
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as f:f.write(Path(__file__).read_bytes())
operation_path=A/'local_range_fresh_restart_operation_readout_v2.json';operation=read(operation_path)
decoder_path=A/'local_range_fresh_decoders_readout_v3.json';decoder=read(decoder_path)
assert operation['complete'] and decoder['complete'] and decoder['passed'] and decoder['decoder_only'] and not decoder['actual_wire_qualified']
staged_job=read(queue.DEFAULT_QUEUE/'jobs/large-sft50-local-range-fresh-decoders-20261019-v1/job.json')
supplemental_path=A/'fresh_decoder_supplemental_source_audit_v1.json';supplemental=read(supplemental_path)
assert supplemental['all_current_bytes_match_pre_run_commits'] and supplemental['all_file_mtimes_predate_run']
expected_sources={**staged_job['source_sha256'],**{r['path']:r['sha256'] for r in supplemental['supplemental_sources']}}
for name in ['large_sft_local_range_binding.py','large_sft_local_range_online_forward.py','large_sft_centered_dual_forward.py','large_sft_local_KV_ring.py','large_sft_shared_local_stage.py']:
    p=H/name;assert sha(p)==expected_sources[str(p)],name
fixture_path=A/'restarted_natural_six_20261019_v1.json';fixture=read(fixture_path)
spec=accounting.checkpoint_spec(R/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors')
tree=ast.parse((H/'large_sft_marlin_resident_pipeline.py').read_text())
stages=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='STAGES' for t in n.targets)))
assert tuple(g for g,_,_ in stages)==compiler.GPUS
measured={(c['physical_gpu'],c['total_tokens']):c['median_packet_seconds']['candidate'] for c in operation['cases']}
forward=[];backward=[]
for example in fixture['examples']:
    total=len(example['input_ids']);ff=[];bb=[]
    for gpu,first,last in stages:
        # Arbitrary dense-service constants choose a first legal ordering only.
        # They are not measured GEMM throughput or a full-model cost prediction.
        rate=(100 if gpu in (2,3,4) else 135)*1e12;arch=3 if gpu in (2,3,4) else 0
        f=[];b=[]
        for chunk,start in enumerate(range(0,total,1024)):
            end=min(start+1024,total);frozen=global_attention=back=0
            for index in range(first,last):
                row=accounting.layer_work(spec,index,total,start,end)
                frozen+=row['frozen_forward']+row['lora_forward'];back+=row['backward']
                if index%6==5:global_attention+=row['attention_forward']
            local=sum(index%6!=5 for index in range(first,last))
            f.append((frozen+global_attention)/rate+local*measured[arch,total][chunk]);b.append(back/rate)
        ff.append(f);bb.append(b)
    forward.append(ff);backward.append(bb)
program=compiler.build(forward,backward)
program.update(operation=ref(operation_path),decoder_proof=ref(decoder_path),
    cost_scope='LocalringFWDpacketmediansfromfreshoperation;dense/globalFWD/BWDmathematicalFLOPswitharbitrary100/135TFperdeviceconstants. Omithead/norm/codec/DMA/allocator/optimizercontention. Initialorderonly;notmeasuredmodelspeedorpredictedMFU. Futureactualserviceprofilemustreplaceproxies.',
    hardware_rates_are_assumptions=True,full_model_MFU_projection_performed=False)
program_path=A/'fresh_six_document_program_v1.json';write(program_path,program)
chosen=program['records'][1]
paths=[archive,supplemental_path,*[Path(r['path']) for r in supplemental['supplemental_sources']],program_path,operation_path,decoder_path,fixture_path,H/'test_large_sft_fresh_program.py',H/'test_large_sft_fresh_transport_probe.py',H/'large_sft_marlin_resident_pipeline.py',Path(queue.__file__)]
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        p=Path(name).absolute()
        if p.is_file() and p.suffix=='.py' and p.is_relative_to(R) and not p.is_relative_to(R/'benchmarks/.venv'):paths.append(p)
site=R/'benchmarks/.venv/lib/python3.12/site-packages'
paths.extend(site/name for name in ['torch/__init__.py','torch/cuda/__init__.py','torch/version.py','torch/distributed/distributed_c10d.py','safetensors/__init__.py','safetensors/torch.py','safetensors/_safetensors_rust.abi3.so','triton/__init__.py'])
paths.append(Path(driver.__file__))
sources={str(p):sha(p) for p in paths};assert not any(p.endswith('.safetensors') for p in sources)
decision='FreshLOCALrangeFP64andcanonicaldecoderproofs passed. Regeneratefirstlegal6docstageprogramafteruserretiredoldtimings; actualFWDmicrocostplusarbitrarydense-serviceproxies chooseorderonly, no MFUprojection. ExactCPUwireblockingdrain1920messages/2304computes andtwo-cycleactualReplayKVpageownershippassed; CPUcannotprovependingCUDAreads/VMMcleanup/GlooD2H-H2D/expandablebuffers. Bundleoriginalsixranktwo-passmemorycanary thenhostrelaypacketcanary, stopfirstfailure. Memoryonlydoesnotclaimglobaldecoderarithmetic. Original180s/12GiBperGPUmemory and120s/6GiBwire bounds;2GiBhost/rank,24GiBqueuehost/26CPU2math/360controller390queue/all0-5exclusive/no6. No modeltraining/weights export/quality/MFUadmission. AppendFIFO; checkresourcesatadmission/completiononly;quiet60sownreceiptwatcher.'
rows={row['physical_gpu']:row for row in chosen['stages']}
memory_plan=dict(mode='six_document_static_KV',updates=0,passes=2,worker_seconds=180,GPU_cap_bytes=12*2**30,rank_host_cap_bytes=2*2**30,
    totals=list(compiler.LENGTHS),fresh_memory_only=True,fresh_local_decoder_proof=ref(decoder_path),planning_receipt=ref(program_path),planning_record=1,
    cases=[dict(physical_gpu=rank,page_mapping=[rows[rank]['page_mapping'][str(doc)] for doc in range(6)],sequence=rows[rank]['operation_sequence'],physical_bundles=rows[rank]['peak_live_KV_pages']) for rank in range(6)],
    expected_torch_commit=torch.version.git_version,expected_cuda_bindings_version=importlib.metadata.version('cuda-bindings'),source_sha256=sources,decision=decision)
worker.validate_memory(memory_plan)
memory_path=A/(label+'.memory.plan.json');write(memory_path,memory_plan)
wire_plan=dict(mode='overlap_wire_packets',updates=0,passes=2,worker_seconds=120,GPU_cap_bytes=6*2**30,rank_host_cap_bytes=2*2**30,
    wire_programs=ref(program_path),wire_record=1,expected_torch_commit=torch.version.git_version,
    expected_c10d_python_sha256=sha(inspect.getfile(dist.isend)),allocator_configuration=allocator.CONFIG,
    host_relay_policy=relay.POLICY,source_sha256=sources,decision=decision)
worker.wire.parent.parent.validate_plan(wire_plan)
wire_path=A/(label+'.wire.plan.json');write(wire_path,wire_plan)
plan=dict(worker_seconds=360,memory_plan=ref(memory_path),wire_plan=ref(wire_path),source_sha256=sources,decision=decision)
write(plan_path,plan)
job=dict(label=label,kind='performance',gpus=list(range(6)),cpu_threads=26,worker_threads=2,max_ram_gib=24,timeout_seconds=390,
    environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8','PYTORCH_ALLOC_CONF':allocator.CONFIG},max_gpu_memory_mib={str(i):14000 for i in range(6)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(plan_path),'--output','{output}'],
    source_sha256={**sources,str(plan_path):sha(plan_path),str(memory_path):sha(memory_path),str(wire_path):sha(wire_path)},decision=decision)
queue.validate(job);write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
boundary=A/'fresh_transport_admission_v1.json';write(boundary,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=32*2**30 and shutil.disk_usage(A).free>=4*2**30
preflight=A/'fresh_transport_preflight_v1.json';write(preflight,dict(manifest=ref(manifest),plan=ref(plan_path),program=ref(program_path),admission=ref(boundary),
    new_unique_CPU_checks=7,CPU_results=['5passed0.32s','2passed0.18s'],historical_unique_aggregate=1018,source_count=len(sources),
    program_order=chosen['order'],stages=[{k:r[k] for k in ['physical_gpu','peak_live_KV_pages','peak_live_host_blocks','peak_live_document_contexts','max_document_contexts']} for r in chosen['stages']],model_admitted=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),order=chosen['order'],running=status['running'],pending=status['pending'],FIFO_preserved=True)))
