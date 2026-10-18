import hashlib,json,os,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
os.sched_setaffinity(0,{31});root=Path('/home/kd/Desktop/proj/gemma_swe');sys.path.insert(0,str(root))
from benchmarks.training_perf import gpu_queue,large_sft_work_queue_probe as worker
import torch
assert not torch.cuda.is_initialized()
art=root/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,d):assert not p.exists();p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
options=subprocess.run(['findmnt','-n','-o','OPTIONS','-T','/alex'],text=True,capture_output=True,check=True).stdout.strip().split(',')
assert 'rw' in options and 'ro' not in options,'Restore artifact storage before preparing GPU jobs'
# Read every prerequisite before writing any preparation artifact.
for prerequisite in ('receive_ahead_GPU3_CUDA_trace_analysis_v1.json','current_overlap_service_gap_and_offload_sensitivity_v1.json'):ref(art/prerequisite)
source=art/'research_sources/large_sft50_prepare_work_queue_v3.py';assert not source.exists();source.write_bytes(Path(__file__).read_bytes())
research=art/'CUDA_work_queue_primary_research_v3.json'
write(research,dict(schema='large_sft_CUDA_work_queue_primary_research_v1',utc=datetime.now(timezone.utc).isoformat(),
 URLs=['https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-device-max-connections',
 'https://docs.nvidia.com/cuda/archive/13.3.0/cuda-programming-guide/03-advanced/advanced-host-programming.html'],
 primary_source_findings='CUDA supports1..32 compute/copy connections, default8 withoutMPS. Independent streams sharing a work queue can serialize. MAX_COPY_CONNECTIONS can override copy queues; settings should precede application/CUDA startup.',
 measured_trigger=dict(trace=ref(art/'receive_ahead_GPU3_CUDA_trace_analysis_v1.json'),service_gap=ref(art/'current_overlap_service_gap_and_offload_sensitivity_v1.json'),
  active_stream_count_is_source_inference=True,inferred_GPU3_streams_at_least=12,inferred_GPU1_streams_at_least=15),
 inference='More live layer-copy and peer streams than default8, plus long receives during inter-document overlap, could create false dependencies. No causal attribution or model speedup follows from documentation.',
 cheapest_test='Fresh-interpreter24stream finite-sleep/add canary at8 versus32 connections, originalPID/queue leases retained, allGPU0-5exclusive, test0/3/4only. NoNCCL/model, no usefulSFT FLOPs. Reject direct training promotion from this proof.',
 next_if_supported='Use original asynchronous wire canary with real delayed readers and distinct copy/compute streams; then a safe-memory matched model experiment. Do not retry181GiB model merely to test an environment variable.'))
sources={str(p.absolute()):sha(p) for p in [Path(worker.__file__),root/'benchmarks/training_perf/test_large_sft_work_queue_probe.py',source,research,
 Path(torch.__file__),Path(torch.cuda.__file__),Path(torch.version.__file__)]}
decision=('Finite CUDA work-queue false-dependency canary motivated by retainedGPU3 receive-ahead CUDA trace and native-overlap backward inflation. '
 'Compare8/32compute+copyconnections in fresh interpreters beforeTorch/CUDA import; preservePID/processgroup/leases. '
 'Each24distinctstreams,2all-pair traversalpasses,20million-cycle finiteblocker,explicitEND-dependency controls,exactBF16constant outputs. '
 'NoNCCL/checkpoint/model/optimizer/SFT credit. Testphysical0/3/4 only, reserveall0-5exclusively/no6. '
 '120sworker150squeue,2CPU/1math/8GiBhost,1GiBTorchGPUcap pertestedcard; no globalenv/driver/service changes. '
 'V1 source-path admission and v2 prerequisite-renaming preparation failures retained; neither queued. V3 keeps logical root-local source paths and exact v1 prerequisite names, checks storage and reads prerequisites before writes. '
 'CPU2regressions pass; aggregate399. AppendexistingFIFO. Cheaper documentation cannot establish whether thisdriver/hardware exposes queue aliasing; thisproof cannot establish actual training causality.')
records=[]
for connections in (8,32):
 label=f'large-sft50-work-queue{connections}-canary-20261018-v3';plan=art/(label+'.plan.json');manifest=art/(label+'.manifest.json')
 p=dict(schema='large_sft_work_queue_canary_plan_v1',connections=connections,physical_gpus=[0,3,4],GPU_UUIDs=[gpu_queue.UUIDS[i] for i in range(6)],
  streams=24,passes=2,sleep_cycles=20_000_000,worker_seconds=120,source_sha256=sources,decision=decision,research=ref(research))
 worker.validate_plan(p);write(plan,p)
 j=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=2,worker_threads=1,max_ram_gib=8,timeout_seconds=150,
  command=[str(root/'benchmarks/.venv/bin/python'),str(Path(worker.__file__).resolve()),'--plan',str(plan),'--output','{output}'],
  source_sha256={**sources,str(plan):sha(plan)},max_gpu_memory_mib={str(i):2048 for i in range(6)},decision=decision)
 gpu_queue.validate(j);write(manifest,j);records.append(dict(connections=connections,plan=ref(plan),manifest=ref(manifest)))
out=art/'work_queue_canary_preflight_v3.json';write(out,dict(schema='large_sft_work_queue_canary_preflight_v1',utc=datetime.now(timezone.utc).isoformat(),source=ref(source),research=ref(research),records=records,
 CPU_new_tests=2,CPU_regression_total=399,CPU_only_preparation=True,GPU_executed=False,training_performance_qualified=False))
print(json.dumps(dict(preflight=ref(out),records=records)))
