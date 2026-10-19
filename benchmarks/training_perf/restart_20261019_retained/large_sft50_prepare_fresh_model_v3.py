import ast,hashlib,json,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_model as worker,large_sft_fresh_model_readout as auditor
from benchmarks.training_perf import large_sft_expandable_NCCL_canary as allocator
from benchmarks.training_perf.large_sft_marlin_resource_prepare import identity
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,d):
    with p.open('x') as f:f.write(json.dumps(d,indent=2,allow_nan=False)+'\n')
label='large-sft50-fresh-model-20261019-v1';plan_path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
assert not plan_path.exists() and not manifest.exists()
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as f:f.write(Path(__file__).read_bytes())
geometry=read(A/'fresh_six_document_program_v1.json')['records'][1]['stages']
host=[]
for row in geometry:
    rank=row['physical_gpu'];_,first,last=next(r for r in worker.parent.parent.STAGES if r[0]==rank)
    width=sum(w for index in range(first,last) for _,w in worker.parent.parent.roots.host_fields(first,index,index in worker.parent.parent.GPU_MLP))
    host.append(dict(physical_gpu=rank,host_slots=row['peak_live_host_blocks'],width=width,physical_host_cache_bytes=row['peak_live_host_blocks']*1024*width*2))
print(json.dumps(dict(preparing=label,host_cache_GiB=sum(row['physical_host_cache_bytes'] for row in host)/2**30,waiting_for_weight_receipt=True)),flush=True)
weight_path=A/'fresh_weight_readout_v1.json';weight_job=queue.DEFAULT_QUEUE/'jobs/large-sft50-fresh-weight-20261019-v1'
while not weight_path.is_file():
    if (A/'fresh_weight_watcher_v1.json').is_file():raise RuntimeError('Weight canary/reader failed; inspect retained receipt, do not enqueue model')
    time.sleep(60)
weight=read(weight_path);assert weight['complete'] and weight['native_CUDA_repack_and_BF16_word_semantics_passed']
assert not weight['passed'] and not weight['all_decode_cost_gates_passed']
decision_path=A/'fresh_quality_policy_v1.json'
decision=dict(schema='large_sft_quality_qualification_user_decision_v1',user_answer=worker.protocol.ANSWER,
    historical_failed_gates_not_rewritten=True,prospective_policy=dict.fromkeys(worker.protocol.POLICY_KEYS,True),
    scope='Recreated from explicit user answer in this conversation, not an old GPU proof. Native trajectory failures remain diagnostic; fixed FP64 and matched heldout quality across seeds are required for promotion.')
write(decision_path,decision)
checkpoint=identity(read(H/'large_sft_review_v84_storage_receipt.json')['actual_checkpoint_identity'])
fixtures=A/'restarted_natural_six_20261019_v1.json';program=A/'fresh_six_document_program_v1.json'
operation=A/'local_range_fresh_restart_operation_readout_v2.json';decoders=A/'local_range_fresh_decoders_readout_v3.json';transport=A/'fresh_transport_readout_v1.json'
paths={archive,decision_path,fixtures,program,operation,decoders,transport,weight_path,
    H/'test_large_sft_fresh_model.py',H/'test_large_sft_fresh_model_readout.py',Path(worker.__file__),Path(auditor.__file__),Path(queue.__file__)}
for label0 in ['large-sft50-fresh-transport-20261019-v1','large-sft50-fresh-weight-20261019-v1']:
    paths.update(Path(p) for p in read(queue.DEFAULT_QUEUE/'jobs'/label0/'job.json')['source_sha256'] if Path(p).is_file())
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        p=Path(name).absolute()
        if p.is_file() and p.suffix=='.py' and p.is_relative_to(R) and not p.is_relative_to(R/'benchmarks/.venv'):paths.add(p)
# Traverse maintained Python imports and literal source basenames without
# importing lazy factory modules or creating a CUDA context. Include source
# generators, lease/optimizer helpers and adapter imports used inside ranks.
tracked=[R/p for p in subprocess.check_output(['git','ls-files','--','benchmarks/training_perf','grpo_workstation_lab/adapters'],cwd=R,text=True).splitlines() if p.endswith('.py')]
runtime_directories={H,H/'research',R/'grpo_workstation_lab/adapters'}
tracked=[p for p in tracked if p.parent in runtime_directories]
index={}
for p in tracked:
    for key in (p.name,p.stem):index.setdefault(key,set()).add(p)
pending=[*paths,H/'research/pm_sft_pcie_controller_v1.py',H/'research/grpo-fullcycle-root-default-20261011-controller-lease-v1.py',H/'research/sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py',H/'research/grpo-fullcycle-large-default-20261011-fullmodel-v1.py']
pending.extend(R/'grpo_workstation_lab/adapters'/name for name in ('qat_bf16_recomputed_policy_v25.py','qat_actor_native_marlin_linear_v4.py','qat_actor_eager_native_norm_forward_v2.py','qat_full_update.py'))
scanned=set()
while pending:
    p=pending.pop()
    if p in scanned or not p.is_file():continue
    paths.add(p);scanned.add(p)
    if p.suffix!='.py':continue
    try:tree=ast.parse(p.read_text())
    except (UnicodeError,SyntaxError):continue
    names=set()
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):names.update(alias.name.rsplit('.',1)[-1] for alias in node.names)
        if isinstance(node,ast.ImportFrom):
            names.update(alias.name for alias in node.names)
            if node.module:names.add(node.module.rsplit('.',1)[-1])
        if isinstance(node,ast.Constant) and isinstance(node.value,str):
            text=node.value
            if '\n' not in text and len(text)<240:names.add(Path(text).name)
    for name in names:
        pending.extend(index.get(name,()))
        # Existing runtime dependencies can be intentionally ignored in Git.
        # Resolve only referenced basenames in the known source directories.
        if name and len(name)<180:
            filenames=[name] if name.endswith('.py') else [name+'.py']
            for filename in filenames:
                for directory in (H,H/'research',R/'grpo_workstation_lab/adapters'):
                    dependency=directory/filename
                    if dependency.is_file():pending.append(dependency)
site=R/'benchmarks/.venv/lib/python3.12/site-packages'
paths.update(site/name for name in ['torch/__init__.py','torch/cuda/__init__.py','torch/version.py','torch/distributed/distributed_c10d.py','triton/__init__.py','vllm/_custom_ops.py','vllm/scalar_type.py','vllm/model_executor/layers/quantization/utils/marlin_utils.py','vllm/_C_stable_libtorch.abi3.so','safetensors/__init__.py','safetensors/torch.py','safetensors/_safetensors_rust.abi3.so'])
paths.add(site/'pynvml.py')
for name in ['baseline32k-large-unused-kv-v1.py','pm_sft_pcie_nvml_v1.py','grpo-fullcycle-root-default-20261011-controller-lease-v1.py','sft31_w4_input_vjp_v1.py']:
    assert H/'research'/name in paths,name
sources={str(p):sha(p) for p in sorted(paths)}
decision='Userauthorizedfreshrestartafterobsoletecachedeletion. FreshlocalrangeFP64/finite/exactwords+canonical3decoderchecks andall6memory/wireproofspassed;preparedweightnativeCUDArepack/all65536scale/groupedoffset/actualcheckpointwordspassed. Preservefailedstandalonedecode/raw<=1costgates:7-24percentdecodeoverhead. Prepared-onlystoragefreestherawmemoryneededfornative31caches;isolatedkernelcostcannotresolvethefullfit/service/transporttradeoff. Oneboundedfullmodelprofileisnecessary;no standalonekernelgainclaimandnofailedgate rewritten. Selfcontainedfresh2updateexecution/profile;notfakeancestraladmissions. PreserveW4A16checkpointall60scalars/rank32qv/6natural192830tokens/2027targets/loss6-2027/AVG6/clip1/AdamW1e-5. Currentnative31stage/root3/copyallocation/highglobalPDS/losslesscache/hostrelayruntimeunchanged;LOCALrangeFWDonlyreplacement. UseoriginalTorchBF16-FP32inputVJP;optionaltileOFFpendingfreshactualincomingsFP64. GlobalarithmeticfreshFP64andfullqualityremainunqualified. Initialprogramproxycostsonly;collect4608measuredstagepacketsbeforerescheduling. 22GiB4090/28GiB5090combinedTorch+externalKV+32MiBmargin,164GiBhost,720sworker780controller810queue/26CPU2math/all0-5exclusive/no6; stopfirstfailure,no capraises. Warmreset+2measuredactualupdates. Exportonehardlinkedadapter/Adamendpointonly,no31Bfrozenweights. Smallgradient/profilereceiptsretained. Trajectorydiagnosticsperexplicituserpolicy;noinventedretiredstep2reference. AppendFIFOandadmission/completionchecks;quiet60sreceiptwatcher.'
plan=dict(schema='large_sft_fresh_model_profile_plan_v1',fresh_model_profile=True,selective_fast_VJP=False,prepared_weight_cost_failure_retained_for_model_profile=True,job_label=label,plan_path=str(plan_path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),artifact_directory=str(A/label),
    mode='pilot',updates=2,minimum_seconds=0,attention='native_pack',
    operation=dict(actual_tokens=[32140,32101,32212,32142,32078,32157],global_target_tokens=2027,learning_rate=1e-5,gradient_clip=1.0),
    GPU_UUIDs=[queue.UUIDS[i] for i in range(6)],cost=dict(worker_seconds=720,controller_seconds=780,host_max_ram_gib=164),
    token_stages=[list(r) for r in worker.parent.parent.STAGES],token_GPU_MLP=list(worker.parent.parent.GPU_MLP),
    inputs=str(fixtures),fresh_fixture=ref(fixtures),checkpoint_identity=checkpoint,
    expected_checkpoint_layer_scalar_sha256='995836889d863ebc75fdbbceb759b611aeadc9e3799a72c6a5b29015719fe180',
    first_gradient_reference=2.2446584701538086,trajectory_diagnostics_only=True,quality_qualification_user_decision=ref(decision_path),norm_native_reductions=False,
    root_anchor_stride=3,root_hash_debug=False,root_anchor_allocation_stream='copy',Torch_quota_rounding_margin_bytes=worker.parent.parent.MARGIN,
    canonical_replicated_endpoint_export=True,diagnostic_worker_version=2,host_relay_policy=worker.parent.wire.POLICY,
    effective_allocator_caps_bytes={str(r):(28 if r in (0,1,5) else 22)*2**30 for r in range(6)},
    model_export_policy='adapters_and_Adam_only_no_frozen_weights',fresh_local_operation=ref(operation),fresh_local_decoders=ref(decoders),fresh_transport=ref(transport),
    marlin_native_decode_operation=ref(weight_path),overlap_wire_programs=ref(program),six_document_planning=ref(program),source_sha256=sources,decision=decision)
worker.validate_plan(plan);write(plan_path,plan)
job=dict(label=label,kind='performance',gpus=list(range(6)),cpu_threads=26,worker_threads=2,max_ram_gib=164,timeout_seconds=810,
    environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8','PYTORCH_ALLOC_CONF':allocator.CONFIG},
    max_gpu_memory_mib={str(i):(30*1024 if i in (0,1,5) else 23*1024) for i in range(6)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(plan_path),'--output','{output}'],
    source_sha256={**sources,str(plan_path):sha(plan_path)},decision=decision)
queue.validate(job);write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
admission=A/'fresh_model_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=180*2**30 and shutil.disk_usage(A).free>=16*2**30
preflight=A/'fresh_model_preflight_v1.json';write(preflight,dict(manifest=ref(manifest),plan=ref(plan_path),admission=ref(admission),host_cache_geometry=host,
    physical_host_cache_bytes=sum(row['physical_host_cache_bytes'] for row in host),source_count=len(sources),source_traversal='MaintainedimportsplusreferencedignoredlegacyPythonbasenamesinexplicitruntimedirectories,loadedmodulesandcomponentproofpins;noGPUinitialization.',
    CPU_validation=['3passed0.29soriginalmodel','2passed0.28sreader','3passed2deselected0.29scost-provenance+nativeVJP'],historical_unique_aggregate=1037,model_memory_admitted=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),running=status['running'],pending=status['pending'],FIFO_preserved=True)),flush=True)
