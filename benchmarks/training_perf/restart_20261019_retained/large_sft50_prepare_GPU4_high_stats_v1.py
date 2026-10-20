"""Admit an actual high-store word proof and combined GPU4 phase cost screen."""
from datetime import datetime,timezone
import hashlib,json,shutil,subprocess,sys
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_GPU4_high_stats_probe as worker
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
def write(path,value):
    with Path(path).open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-GPU4-high-stats-20261020-v1';assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
test=A/'GPU4_high_stats_CPU_v1.log';assert '4 passed' in test.read_text()
profile_path=A/'GPU4_packet_profile_readout_v1.json';profile=read(profile_path)
trace_path=A/'GPU4_packet_trace_analysis_v1.json';trace=read(trace_path)
assert profile['passed'] and profile['all18_owned_gradient_words_exact'] and profile['all880_endpoint_words_exact']
assert trace['all16_packet_annotations_and_correlated_CUDA_kernels_verified'] and trace['physical_gpu']==4
manifest,geometry,closure,initial=worker.metadata.load_capture(worker.DIAGNOSTIC_JOB,47);assert geometry==(None,32212,4)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='The previous current GPU4 pending-KV epilogue passed all 24 fixed native/candidate FP64, zero, outlier, forward/statistics and tail checks, but gained only 8.86-9.03 percent in standalone backward and projected 0.990-1.007 seconds of stage service saving. It remains unpromoted under its declared 1.10/1.25 gates. The actual GPU4 trace also identifies native softmax-statistics packing. The single-product frame ignores its low probability plane; the maintained high-softmax-stats prototype removes that allocation/store while retaining native FP32 high/statistics/probability math. This new composition binds that exporter only in the single-product frame. Dual-product controls and shared exporter modules remain unchanged. Before timing, every full synthetic normal/zero/outlier and actual global47/Doc2 output, dQ/dK/dV and FP32 statistics value from high-store removal alone must match original words. The combined high-store plus pending epilogue must also pass both native/candidate unchanged FP64 groups 0/3 on actual inputs and group 0 on outliers, full analytic zero and tail checks. Four relevant CPU regressions pass. Paired cost now explicitly times both forward and backward, with provider construction outside the clock, device joins and an unreported warm pair before two order-reversed pairs for each 32140/32212 shape. Predeclare each phase nonregressing and projected 12-global-document total GPU4 service saving at least 1.25 seconds in every pair. This tests an additional forward optimization, not a retrospective promotion or gate relaxation for the failed backward-only candidate. The service threshold follows the remaining roughly 0.60-second loop gap and current conditional GPU4 path sensitivity; it is not a predicted model speedup or hardware bound. One 240-second worker, 270-second queue, GPU4 10 GiB, host 16 GiB and two CPUs; reserve GPUs 0-5 for isolated cost, exclude GPU6. No application changes, frozen-weight/reference exports, model updates or MFU credit. Actual full-model performance/memory, sustained 600-second counters/energy, and longer native quality across seeds remain required.'
cost_path=A/'GPU4_high_stats_cost_review_v1.json';write(cost_path,dict(decision=why,CPU_tests=ref(test),profile=ref(profile_path),trace_analysis=ref(trace_path),
    original_FP64_policy=worker.capture.PREDECLARED_POLICY,minimum_GPU4_total_service_saving_seconds=1.25,cost_scope='forward_plus_backward',
    phase_regressions_allowed=False,accuracy_gates_changed=False,actual_model_or_sustained50_qualified=False))
paths={archive,Path(worker.__file__),H/'test_large_sft_fresh_GPU4_high_stats_probe.py',H/'test_large_sft_pending_KV_epilogue.py',H/'test_large_sft_high_softmax_stats.py',A/'GPU4_pending_KV_readout_v1.json',test,profile_path,trace_path,cost_path}
result_root=R/'benchmarks/results'
def alias(path):
    path=Path(path)
    return result_root/path.resolve().relative_to(result_root.resolve()) if path.resolve().is_relative_to(result_root.resolve()) else path
paths.update(alias(path) for path in closure)
paths.update(alias(row['path']) for row in manifest['tensors'].values());paths.add(alias(manifest['actual_model_samples']['path']))
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
control_plan=A/'large-sft50-cache33-model-20261020-v1.plan.json';paths.add(control_plan)
sources={**read(control_plan)['source_sha256'],**{str(path):ref(path)['sha256'] for path in paths}}
for path,digest in sources.items():assert ref(path)['sha256']==digest,('Unreviewed source drift',path)
plan=dict(schema='large_sft_fresh_GPU4_high_stats_plan_v1',physical_gpus=[4],worker_seconds=240,GPU_GiB=10,host_GiB=16,
    GPU_UUIDs=[queue.UUIDS[rank] for rank in range(6)],
    cases=[[32140,'normal'],[32212,'normal'],[16384,'zero'],[16384,'outlier']],original_FP64_policy=worker.capture.PREDECLARED_POLICY,
    actual_FP64_heads=[0,3],minimum_GPU4_total_service_saving_seconds=1.25,cost_scope='forward_plus_backward',
    actual_operands=[dict(diagnostic_job=str(worker.DIAGNOSTIC_JOB),layer=47)],source_sha256=sources,decision=why)
plan_path=A/(label+'.plan.json');write(plan_path,plan)
job=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=2,worker_threads=2,max_ram_gib=16,timeout_seconds=270,
    environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},max_gpu_memory_mib={str(rank):12*1024 for rank in range(6)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(plan_path),'--output','{output}'],
    source_sha256={**sources,str(plan_path):ref(plan_path)['sha256']},decision=why)
queue.validate(job);job_path=A/(label+'.manifest.json');write(job_path,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
memory=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
assert not status['paused'] and memory>=24*2**30 and shutil.disk_usage(A).free>=16*2**30
write(A/'GPU4_high_stats_preflight_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=memory,disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True),
    job=ref(job_path),plan=ref(plan_path),cost=ref(cost_path),CPU_tests=ref(test),MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,FIFO_preserved=True)))
