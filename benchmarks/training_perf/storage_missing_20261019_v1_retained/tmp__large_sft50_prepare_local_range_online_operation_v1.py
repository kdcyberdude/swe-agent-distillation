import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';H=R/'benchmarks/training_perf';sys.path.insert(0,str(R))
from benchmarks.training_perf import gpu_queue as queue,large_sft_local_range_online_probe as worker
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,d):
    with Path(p).open('x') as f:f.write(json.dumps(d,indent=2,allow_nan=False)+'\n')
source=A/'research_sources'/Path(__file__).name
with source.open('xb') as f:f.write(Path(__file__).read_bytes())
reader=Path('/tmp/large_sft50_read_local_range_online_operation_v1.py');reader_archive=A/'research_sources'/reader.name
with reader_archive.open('xb') as f:f.write(reader.read_bytes())
compile_path=A/'local_range_online_CPU_compile_readout_v1.json';compiled=read(compile_path)
assert compiled['success'] and compiled['prototype']==ref(Path(worker.candidate.__file__))
old_op=A.parent/'gpu_queue/jobs/large-sft40-centered-local-gpu2-20261016-v1/worker/result.json';old=read(old_op)
old_5090=A.parent/'gpu_queue/jobs/large-sft40-centered-local-gpu5-20261016-v1/worker/result.json';assert read(old_5090)['candidate_selected_screen_pass']
production_path=A/'large-sft50-host-relay-model-pilot2-20261019-v1.plan.json';production=read(production_path)
control_modules=[worker.ring,worker.ring.parent,worker.ring.parent.current,worker.ring.parent.current.forward,worker.ring.parent.current.forward.parent]
for module in control_modules:
    assert production['source_sha256'][module.__file__]==sha(module.__file__),'Production local-control source differs'
native_source=worker.ring.forward_source();native_hash=hashlib.sha256(native_source.encode()).hexdigest()
decision=A/'local_range_online_operation_decision_v1.json'
write(decision,dict(schema='large_sft_local_range_online_operation_decision_v1',utc=datetime.now(timezone.utc).isoformat(),source=ref(source),previous_review=ref(A/'first_principles_review_v134.json'),
    offline_compile=ref(compile_path),old_fixed_4090=ref(old_op),old_fixed_5090=ref(old_5090),current_recipe=ref(production_path),native_forward_source_sha256=native_hash,
    mechanism='CenteredFP32online max/denominator/numerator withhigh+residualBF16PV. Samefullcenteredoperationmath; adaptONLYquery/KVbase pointersandcausal/slidingrange masks tocurrentlocalFrame. Preserve nativebackward,globalsoftmaxstats,loss/QAT/rank32/optimizer/objective. Currentcontrol isactualproductionlocal QKbatch/nativewarp dualpack/perheadPV ring, notold0.126sfull-documentcontrol.',
    why_now='Earliercenteredlocal arithmetic passedretainedFP64/semantic screens butmodelwarmnorm2.5307vs2.2447failedold5percenttrajectorygate. UserapprovedfixedFP64plusmatchedheldoutacrossseeds withtrajectorydiagnostic. ReassessLOCAL ONLY incurrenttoken executor; no outlier/tolerance relaxation andno globalstatsreplacement. Priorcachecostrouteclosedbeforemodel at2.030/1.992s; seekdifferentforwardlaunch/memorymechanism.',
    CPU=dict(commits=['54270aec194','a7a154e7a33','f37403c449d'],new_unique_tests=12,historical_unique_aggregate=978,
        coverage='Generatedactualindex/mask AST acrossall7supportednatural32Klengths/all32packetstarts/first+lastM32blocks; maskslegalkeysets/readbounds/tails exact. Sourceinverse exceptdeclaredcentering/address seams; exactfullcenteredarithmeticsource correspondence. MetadataboundsrejectstaleKbase/end. Ringvisit/outputweakrefretirement andall32headFP64reference checkedagainstindependent CPUfullattention. Priorunchangedtestsnotrepeated.',
        codegen='SM89REG237/SM120REG152,57,344dynamicsharedbytes,stack/local0 both; originalM32N64/8warps/1stage unchanged. Runtimequerylength/start/base/keylength, no tokenstartconstexprgrid. Offlinecompile alone is not numerical/performance admission.'),
    gates='AlltestedrangeYwords equalunchangedcenteredfullreference onall32packets; freshFP64Yall32queryheads/11positions/alllegalkeys onactual32212 withoriginalfinite/L2/excess/outlierandzero-leak gates forBOTHnative/candidate; singletonquery0exactV andzeroVfirst/interior/tail. NativeVJP remainsunchanged; retainedunchangedbackwardFP64/semantics provenance ONLY, nofreshwholemodelgradientclaim. Sixnaturalprefixshapesgeomproxies, allcompilehandlesloadedbefore7balancedvisits, compilecountsunchanged. Bothfirsttwo visits<.95costratio triggersstopbeforefurthershapes/cards; untestedcasesstayuntested.',
    cost='One180sworker/210squeue,8GiBworker10GiBqueuehost,8GiBTorchGPU/10000MiBqueuecap; performanceexclusive0-5/sequentialphysical3then0/no6/FIFO,6CPU2math. No model/checkpoint/weights exports orcapturedtensorinputduplication. Source snapshotscode/metadataonly; verifyexistingQKVtensorhashes inplace. SameCUBLAS4096:8/connections8/precisionflags. NoNCCL/driver/clockchanges.',
    decision='Admitoneboundedlocalrange numerical+CURRENTwholeringcostprobe only. Standaloneoldtimings/CPUcompile/prototype do notadmitstage/model/quality/sustained.',model_admitted=False,MFU_qualified=False))
paths=[source,reader_archive,decision,compile_path,Path(worker.__file__),Path(worker.candidate.__file__),Path(worker.reference.__file__),
    H/'test_large_sft_local_range_online_forward.py',H/'test_large_sft_local_range_online_probe.py',H/'test_large_sft_centered_dual_forward.py',
    old_op,old_5090,A/'first_principles_review_v134.json']
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        p=Path(name).absolute()
        if p.suffix=='.py' and (p.is_relative_to(H) or p.is_relative_to(R/'grpo_workstation_lab')):paths.append(p)
site=R/'benchmarks/.venv/lib/python3.12/site-packages'
paths.extend(site/n for n in ('torch/__init__.py','torch/cuda/__init__.py','torch/version.py','triton/__init__.py','safetensors/__init__.py','safetensors/torch.py','safetensors/_safetensors_rust.abi3.so'))
paths.extend([A/'research_sources/SoftMax.cu',A/'research_sources/pytorch-LICENSE'])
paths.extend((A/'native_warp_build_v1').glob('*.so'))
sources={str(p):sha(p) for p in paths};assert not any(p.endswith('.safetensors') for p in sources)
label='large-sft50-local-range-online-forward-20261019-v1';plan_path=A/(label+'.plan.json')
plan=dict(schema='large_sft_local_range_online_operation_plan_v1',devices=[3,0],worker_seconds=180,GPU_cap_bytes=8*2**30,host_bound_GiB=8,
    lengths=worker.LENGTHS,timing_rotations=7,updates=0,early_two_primary_speedup=.95,policy=old['predeclared_policy'],capture=old['capture_manifest']['tensors'],
    retained_qualified_operation=ref(old_op),native_forward_source_sha256=native_hash,source_sha256=sources,decision=read(decision)['decision']+' '+read(decision)['cost'])
worker.validate_plan(plan);write(plan_path,plan)
job=dict(label=label,kind='performance',gpus=list(range(6)),cpu_threads=6,worker_threads=2,max_ram_gib=10,timeout_seconds=210,
    environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},max_gpu_memory_mib={str(i):10000 for i in range(6)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(plan_path),'--output','{output}'],
    source_sha256={**sources,str(plan_path):sha(plan_path)},decision=plan['decision'])
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True))
available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
boundary=A/'local_range_online_operation_admission_boundary_v1.json'
write(boundary,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=queue.sample(queue.LAB),
    MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=16*2**30 and shutil.disk_usage(A).free>=2*2**30
preflight=A/'local_range_online_operation_preflight_v1.json'
write(preflight,dict(plan=ref(plan_path),manifest=ref(manifest),decision=ref(decision),admission=ref(boundary),source_count=len(sources),
    source_snapshot_bytes=sum(Path(p).stat().st_size for p in sources),captured_tensor_inputs_duplicated=False,
    new_unique_CPU_tests=12,historical_unique_CPU_tests=978,model_admitted=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),source_count=len(sources),FIFO_preserved=True,running=status['running'],pending=status['pending'])))
