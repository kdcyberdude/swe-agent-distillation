"""Queue one bounded CPU reuse of closed traces; do not compete with GPU trainers."""
import hashlib,json,sys
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R))
from benchmarks.training_perf import gpu_queue as queue,large_sft_completion_poll_sensitivity as worker
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    with Path(path).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
def write(path,value):
    with path.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-completion-poll-sensitivity-CPU-20261020-v1';assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
directory=queue.DEFAULT_QUEUE/'jobs/large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v4';job=read(directory/'job.json');plan_path=Path(job['command'][job['command'].index('--plan')+1]);plan=read(plan_path)
proof=A/'cache33_sustained_seed7_readout_v4.json';assert read(proof)['passed']
traffic=A/'GPU0_cache_traffic_readout_v1.json';trace=Path(read(traffic)['trace']['path'])
paths={archive,Path(worker.__file__),proof,traffic,trace,directory/'job.json',plan_path,Path(plan['inputs']),
    *(directory/f'worker/rank{rank}.result.json' for rank in range(6))}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
why='The valid49.479percent600 needs about1percentmorethroughput. Read current packet bounds and retained5.791sGPU0trace before any observer-cadence model change. Original source checks completion events every1ms, separately from actual interGPUprogress. Trace has18066cudaEventQuery calls across multiple main/autograd/other threads; no observer-thread attribution or causal saving is established. Reproduce unchanged original600/all10minute credit exactly, then add1/5/10/20ms positive upper-bound delays and verify credit never increases. This sensitivity is not a speed projection or a weaker accounting rule. Keep originalPM20/owner100ms/wire polling unchanged. Source/header/fixture remain original; no new GPU work, CUDA initialization, model export or service action. One1CPU8GiB120s queued analysis avoids physical-core interference with the pending rankCPU GPU pilot. QueueFIFO, no duplicate control or GPU rerun.'
cost=A/'completion_poll_sensitivity_cost_v1.json';write(cost,dict(decision=why,CPU_threads=1,host_GiB=8,seconds=120,GPU_work=False,MFU_qualified=False))
paths.add(cost);sources={str(path):ref(path)['sha256'] for path in paths}
job=dict(label=label,kind='cpu',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=8,timeout_seconds=120,
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--output','{output}/result.json'],source_sha256=sources,decision=why)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job);queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,CPU_only=True,FIFO_preserved=True)))
