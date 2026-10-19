"""Prepare, without enqueueing, the bounded matched original-native control."""
import hashlib,json,sys,uuid
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_native_quality_run as worker,large_sft_fresh_native_quality_readout as reader
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-fresh-native-quality-seed7-20261019-v1';old=read(A/'large-sft50-GPU4-VJP-model-20261019-v1.plan.json')
control=A/'fresh_global47_readout_v3.json';proof=read(control);assert proof['passed'] and proof['full_model_memory_admitted_for_this_short_run']
audit=A/'matched_initial_adapter_CPU_audit_v1.json';initial=read(audit);heldout=A/'restarted_quality_holdout44_20261019_v1.json'
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
cost=A/'native_quality_seed7_cost_review_v1.json'
why='Fresh per-operation FP64 and all220 initial-byte checks cannot establish the trained original-native held-out endpoint. Retired native outcomes were deleted; no cached native training or scores are reused. One reset warmup plus two genuine native updates, original common-native holdout44 scoring and source/replica/payload/energy joins supply the missing short-control arm. This is a prerequisite quality screen, not longer or multiple-seed convergence. Keep original FSDP/attention/reduction/quantization/rank32/globalbatch6/clip1/Adam1e-5, seed7 and exact input masks. Native Torch allocator remains22GiB per rank;24GiB queue total caps additionally cover CUDA/NCCL allocations. No frozen export; one shared adapter/Adam endpoint only. Do not enqueue ahead of the already prepared GPU2 arithmetic successor.'
write(cost,dict(schema='large_sft_fresh_native_quality_cost_review_v1',job_label=label,seed=7,measured_updates=2,
    worker_seconds=1200,controller_seconds=1260,queue_seconds=1290,host_GiB=192,Torch_allocator_GiB_each=22,
    queue_GPU_cap_GiB_each=24,exclusive_GPUs=list(range(6)),closed_candidate_control=ref(control),
    admit_one_original_native_control=True,original_training_arithmetic_unchanged=True,why_cheaper_evidence_is_insufficient=why,
    numerical_change_to_native=False,MFU_qualified=False,training_quality_qualified=False))
validation=A/'native_quality_seed7_CPU_validation_v1.json'
write(validation,dict(worker_tests='3passed0.19s',seed_tests='2passed0.91s',admission_tests='2passed0.48s; allocator/total-cap distinction1passed1deselected0.52s',
    reader_tests='5passed2.60s',real_payload_reader=ref(A/'native_quality_payload_real_endpoint_CPU_audit_v1.json'),
    new_admission_and_payload_tests=7,historical_unique_tests=1123,original_formula_and_public_FSDP_seam_preserved=True,
    all220_initial_byte_and60_checkpoint_scalar_GUARDS=True,holdout_policy=reader.quality.POLICY,
    trajectory_diagnostics_not_qualification_gate=True,prepared_only=True,GPU_admitted=False))
paths={archive,Path(worker.__file__),Path(reader.__file__),cost,validation,control,audit,Path(initial['metadata']['path']),
    Path(initial['native_initializer']['path']),heldout,R/'benchmarks/resum_training.py',Path(old['checkpoint_identity']['path']).parent/'config.json',
    H/'test_large_sft_fresh_native_quality_run.py',H/'test_large_sft_fresh_native_quality_worker.py',H/'test_large_sft_fresh_native_quality_readout.py',
    H/'test_large_sft_fresh_native_seed.py',H/'restart_20261019_retained/large_sft50_watch_native_quality_seed7_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**old['source_sha256'],**{str(path):sha(path) for path in paths}}
for path,digest in sources.items():assert sha(path)==digest,('Unreviewed source drift',path)
path=A/(label+'.plan.json')
plan=dict(schema='large_sft_fresh_original_native_quality_plan_v1',job_label=label,plan_path=str(path),
    queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),artifact_directory=str(A/label),
    mode='pilot',attention='native',updates=2,minimum_seconds=0,seed=7,native_default_allocator=True,
    GPU_UUIDs=old['GPU_UUIDs'],operation=old['operation'],checkpoint_identity=old['checkpoint_identity'],
    expected_checkpoint_layer_scalar_sha256=old['expected_checkpoint_layer_scalar_sha256'],
    inputs=old['inputs'],fresh_fixture=old['fresh_fixture'],quality_fixture=ref(heldout),
    quality_qualification_user_decision=old['quality_qualification_user_decision'],matched_initial_adapter_CPU_audit=ref(audit),
    native_quality_cost_review=ref(cost),root_admission=dict(admitted=True,attempt_id=uuid.uuid4().hex),
    cost=dict(worker_seconds=1200,controller_seconds=1260,host_max_ram_gib=192,allocator_bytes={str(rank):22*2**30 for rank in range(6)}),
    model_export_policy='adapters_and_Adam_only_no_frozen_weights',source_sha256=sources,decision=why)
worker.validate_plan(plan);write(path,plan)
job=dict(label=label,kind='performance',gpus=list(range(6)),cpu_threads=26,worker_threads=4,max_ram_gib=192,timeout_seconds=1290,
    max_gpu_memory_mib={str(rank):24*1024 for rank in range(6)},
    environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8','PYTORCH_ALLOC_CONF':'','PYTORCH_CUDA_ALLOC_CONF':''},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}'],
    source_sha256={**sources,str(path):sha(path)},decision=why)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
prepared=A/'native_quality_seed7_prepared_v1.json';write(prepared,dict(plan=ref(path),manifest=ref(manifest),cost_review=ref(cost),
    CPU_validation=ref(validation),enqueued=False,GPU_admitted=False,require_GPU2_successor_priority_and_actual_admission_snapshot=True,
    requirement='Before enqueue: preserve FIFO, confirm GPU2 arithmetic job already enqueued, check actual queue/owners/leases/ports, MemAvailable>=208GiB and disk>=8GiB.'))
print(json.dumps(dict(prepared=ref(prepared),enqueued=False,GPU_admitted=False)))
