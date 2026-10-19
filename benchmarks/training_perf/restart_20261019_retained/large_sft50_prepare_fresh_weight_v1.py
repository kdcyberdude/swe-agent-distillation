import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_weight_probe as worker
from benchmarks.training_perf.large_sft_marlin_resource_prepare import identity
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,d):
    with p.open('x') as f:f.write(json.dumps(d,indent=2,allow_nan=False)+'\n')
label='large-sft50-fresh-weight-20261019-v1';plan_path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
assert not plan_path.exists() and not manifest.exists()
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as f:f.write(Path(__file__).read_bytes())
checkpoint=identity(read(H/'large_sft_review_v84_storage_receipt.json')['actual_checkpoint_identity'])
geometry_path=A/'fresh_weight_CPU_geometry_v1.json';write(geometry_path,worker.geometry())
paths=[archive,geometry_path,Path(worker.__file__),Path(worker.parent.__file__),Path(worker.candidate.__file__),Path(queue.__file__),H/'test_large_sft_fresh_weight_probe.py',H/'research/sft31_w4_input_vjp_v1.py',H/'large_sft_review_v84_storage_receipt.json']
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        p=Path(name).absolute()
        if p.is_file() and p.suffix=='.py' and p.is_relative_to(R) and not p.is_relative_to(R/'benchmarks/.venv'):paths.append(p)
site=R/'benchmarks/.venv/lib/python3.12/site-packages'
paths.extend(site/name for name in ['torch/__init__.py','torch/cuda/__init__.py','torch/version.py','triton/__init__.py','vllm/_custom_ops.py','vllm/model_executor/layers/quantization/utils/marlin_utils.py','vllm/model_executor/layers/quantization/utils/marlin_utils_test.py','vllm/_C_stable_libtorch.abi3.so','safetensors/__init__.py','safetensors/torch.py','safetensors/_safetensors_rust.abi3.so'])
sources={str(p):sha(p) for p in paths}
decision='Rebuildexistingselectedprepared-onlynative31weightdecode_v3proofafterauthorizedcachedeletion. Unchanged8-casecanary:all65536BF16scalestoragewords/all16nibbles,groupedQKV/repeatedKV/offsets,actualcheckpointlayer20gateand17globalQ,onphysicalGPU3/0sequentially. NativeCUDArepackandindependentrawdecodeexactwordsmandatory. Prospectiveperprojectiondecode/rawcostratio<=1.0;3warm20reps. CPUinstalledprimarypermutationandall65536scalewordinversionpassed. Removeonlydeletedfailed-ancestorprovenance;nohistoricalpassfabrication. Original120sworker/1GiBGPU/8GiBhost/0updates;150squeue/2CPU1math/all0-5exclusive/no6. Noarithmeticchange/modelweights export/modeltraining/MFUcredit. AppendFIFO;admissionandcompletionresourcechecksonly.'
plan=dict(devices=[3,0],worker_seconds=120,GPU_cap_bytes=2**30,host_bound_GiB=8,updates=0,
    marlin_CPU_geometry=ref(geometry_path),marlin_grouped_CPU_geometry=ref(geometry_path),checkpoint=checkpoint['path'],checkpoint_identity=checkpoint,
    Marlin_64x32_decoder_v3=True,fresh_restart=True,tested_decoder_source=ref(worker.candidate.__file__),maximum_decode_to_raw_cost_ratio=1.0,source_sha256=sources,decision=decision)
worker.validate_plan(plan);write(plan_path,plan)
job=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=2,worker_threads=1,max_ram_gib=8,timeout_seconds=150,
    environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},max_gpu_memory_mib={str(i):3072 for i in range(6)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(plan_path),'--output','{output}'],
    source_sha256={**sources,str(plan_path):sha(plan_path)},decision=decision)
queue.validate(job);write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
admission=A/'fresh_weight_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=16*2**30 and shutil.disk_usage(A).free>=2**30
preflight=A/'fresh_weight_preflight_v1.json';write(preflight,dict(manifest=ref(manifest),plan=ref(plan_path),admission=ref(admission),CPU_validation='3passed1.08s',historical_unique_aggregate=1026,model_admitted=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),running=status['running'],pending=status['pending'],FIFO_preserved=True)))
