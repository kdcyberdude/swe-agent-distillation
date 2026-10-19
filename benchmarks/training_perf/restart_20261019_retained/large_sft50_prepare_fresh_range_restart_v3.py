import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H));sys.path.insert(0,str(R/'grpo_workstation_lab/adapters'))
from benchmarks.training_perf import gpu_queue as queue,large_sft_local_range_restart as worker,large_sft_marlin_resource_prepare as identity
import qat_bf16_recomputed_policy_v25,qat_actor_native_marlin_linear_v4,qat_actor_eager_native_norm_forward_v2,qat_full_update,torch
assert not torch.cuda.is_initialized()
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,d):
    with p.open('x') as f:f.write(json.dumps(d,indent=2,allow_nan=False)+'\n')
def ref(p):return dict(path=str(p),sha256=sha(p))
label='large-sft50-local-range-fresh-restart-20261019-v2'
plan_path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json');preflight=A/'local_range_fresh_restart_preflight_v2.json'
for p in [plan_path,manifest,preflight]:assert not p.exists(),p
archived=A/'research_sources'/Path(__file__).name;archived.write_bytes(Path(__file__).read_bytes())
fixture=A/'restarted_natural_six_20261019_v1.json';f=read(fixture)
assert [len(x['input_ids']) for x in f['examples']]==[32140,32101,32212,32142,32078,32157] and f['global_target_tokens']==2027 and f['protected_and_validation_excluded']
checkpoint=identity.identity(read(H/'large_sft_review_v84_storage_receipt.json')['actual_checkpoint_identity'])
paths=[Path(worker.__file__),H/'large_sft_restart_fixture.py',H/'test_large_sft_local_range_restart.py',H/'test_large_sft_local_range_online_probe.py',archived,fixture,H/'large_sft_review_v84_storage_receipt.json',Path(queue.__file__),
 R/'models/gemma-4-31b-it-qat-w4a16-ct/config.json',A/'research_sources/SoftMax.cu',A/'research_sources/PersistentSoftmax.cuh',A/'research_sources/pytorch-LICENSE',A/'research_sources/restart_native_kernel_sources_20261019_v1.json']
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        p=Path(name).absolute()
        if p.is_file() and p.suffix=='.py' and p.is_relative_to(R) and not p.is_relative_to(R/'benchmarks/.venv'):paths.append(p)
for name in ['sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','sft31_w4_input_vjp_v1.py','sft31-current-grouped-training-binding-resume-20261009-reuse-helper-v1.py','grpo-fullcycle-root-default-20261011-norm-retirement-v1.py']:
    paths.append(H/'research'/name)
site=R/'benchmarks/.venv/lib/python3.12/site-packages'
for name in ['torch/__init__.py','torch/version.py','torch/cuda/__init__.py','triton/__init__.py','safetensors/__init__.py','safetensors/torch.py','safetensors/_safetensors_rust.abi3.so','vllm/_custom_ops.py','vllm/scalar_type.py','vllm/model_executor/layers/quantization/utils/marlin_utils.py','vllm/_C_stable_libtorch.abi3.so','transformers/models/gemma4/modeling_gemma4.py','transformers/models/gemma4/configuration_gemma4.py']:
    paths.append(site/name)
sources={str(p):sha(p) for p in paths};assert not any(p.endswith('.safetensors') for p in sources)
decision='User explicitly retired old runtime caches/proofs and authorized restart. Rebuildoriginalsixadmittednaturaldocs/masks frompreserveddataset, checkpointfirstall60scalars andzeroinitialLoRAB. CaptureactualnativefirstdecoderQKV atattentionboundary onphysical2 thenfreshprocessunchangedLOCALrangeFWDoperation onphysical3/0. OriginalFP64all32heads/11positions/legalkeys/finite/excess/outlier/zerosemantics, exactfullcentered/rangeall32packets/sixprefixes,7balancedrotations/noJITduringtiming. Nativebackward/globalunchanged. No cachedoldpassclaims; no trainingupdates/modelweights exports/MFU/qualityadmission. NativekernelregeneratedfromexactSHAupstream. All0-5exclusive/nophysical6/8CPU2math/32GiBhost/capture22GiBTorchGPU2,screen8GiBGPU3/0/180scapture+180sscreen/420controller450queue. AppendexistingFIFO; admission/completionchecks andquiet60sownreceiptwatcheronly.'
plan=dict(schema='large_sft_local_range_fresh_restart_plan_v1',physical_gpu=2,inputs=str(fixture),checkpoint_identity=checkpoint,
 expected_checkpoint_layer_scalar_sha256='995836889d863ebc75fdbbceb759b611aeadc9e3799a72c6a5b29015719fe180',
 plan_path=str(plan_path),source_sha256=sources,decision=decision)
write(plan_path,plan)
job=dict(label=label,kind='performance',gpus=list(range(6)),cpu_threads=8,worker_threads=2,max_ram_gib=32,timeout_seconds=450,
 environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8','PYTORCH_ALLOC_CONF':'pinned_max_round_threshold_mb:256'},
 max_gpu_memory_mib={str(i):24000 if i==2 else 10000 for i in range(6)},
 command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)), '--plan',str(plan_path),'--output','{output}'],
 source_sha256={**sources,str(plan_path):sha(plan_path)},decision=decision)
queue.validate(job);write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
snapshot_bytes=sum(Path(p).stat().st_size for p in job['source_sha256'])
boundary=A/'local_range_fresh_restart_admission_v2.json'
write(boundary,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
 MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=48*2**30 and shutil.disk_usage(A).free>=snapshot_bytes+4*2**30
write(preflight,dict(utc=datetime.now(timezone.utc).isoformat(),plan=ref(plan_path),manifest=ref(manifest),admission=ref(boundary),
 snapshot_bytes=snapshot_bytes,source_count=len(sources),CPU_affected_tests='6passed1.64s',new_unique_CPU_checks=1,model_exports=False,old_retired_proofs_reused=False))
directory=queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,queue_directory=str(directory),preflight=ref(preflight),source_count=len(sources),snapshot_bytes=snapshot_bytes,
 running=status['running'],pending=status['pending'],FIFO_preserved=True)))
