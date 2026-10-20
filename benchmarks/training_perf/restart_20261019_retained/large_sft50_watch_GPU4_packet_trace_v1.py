"""Quietly admit one CPU correlation analysis after the exact GPU4 reader."""
import json,os,subprocess,sys,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_GPU4_packet_trace_analysis as worker
Q=queue.DEFAULT_QUEUE/'jobs';D=Q/'large-sft50-GPU4-packet-profile-model-20261020-v1';C=Q/'large-sft50-GPU4-packet-profile-reader-20261020-v1'
def read(path):return json.loads(Path(path).read_text())
def ref(path):return dict(path=str(path),sha256=worker.parent.sha(path))
def write(path,value):
    with Path(path).open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def status():return json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True))
def wait(directory):
    began=time.monotonic()
    while not (directory/'receipt.json').is_file():
        assert time.monotonic()-began<21600,'Inspect existing job; do not duplicate'
        time.sleep(60)
    return read(directory/'receipt.json')
label='large-sft50-GPU4-packet-trace-CPU-20261020-v1';assert not (Q/label).exists()
assert '2 passed' in (A/'GPU4_packet_trace_CPU_v1.log').read_text()
assert wait(D)['exit_code']==0 and wait(C)['exit_code']==0
path=C/'worker/result.json';proof=read(path)
assert proof['passed'] and proof['all18_owned_gradient_words_exact'] and proof['all880_endpoint_words_exact']
assert proof['instrumented_kernel_trace_closed'] and proof['profile_excluded_from_performance_promotion']
record=proof['GPU4_packet_kernel_profile']['trace'];original=Path(record['path'])
result_root=R/'benchmarks/results';trace=result_root/original.resolve().relative_to(result_root.resolve());assert trace.resolve()==original.resolve()
assert worker.parent.sha(trace)==record['sha256']
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
paths={archive,path,trace,H/'test_large_sft_fresh_GPU4_packet_trace_analysis.py',A/'GPU4_packet_trace_CPU_v1.log',D/'receipt.json',C/'receipt.json'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        source=Path(name).absolute()
        if source.is_file() and source.suffix=='.py' and source.is_relative_to(R) and not source.is_relative_to(R/'benchmarks/.venv'):paths.add(source)
job=dict(label=label,kind='cpu',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=8,timeout_seconds=180,
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--readout',str(path),'--output','{output}/result.json'],
    source_sha256={str(source):worker.parent.sha(source) for source in paths},
    decision='One1CPU8GiB180s analysis of alreadyretained16GPU4packet traces only after original18gradient/880state and traceintegrity reader passes. Unchanged testedGPU0 correlation algorithm with only device4/schema substitution. Match actual launchcorrelations across autograd threads, perowner ownthread, retain tails. NoGPU retraining or speedupclaim; intentional collectiongaps are not idle time. PreserveFIFO; twoCPUregressions pass.')
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
write(A/'GPU4_packet_trace_admission_v1.json',dict(queue_status=status(),manifest=ref(manifest),watcher_PID=os.getpid()))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label)),flush=True)
T=Q/label;receipt=wait(T);target=A/'GPU4_packet_trace_analysis_v1.json'
if receipt['exit_code']==0:
    with target.open('xb') as file:file.write((T/'worker/result.json').read_bytes())
write(A/'GPU4_packet_trace_closure_v1.json',dict(receipt=ref(T/'receipt.json'),queue_status=status(),readout=ref(target) if receipt['exit_code']==0 else None,MFU_qualified=False))
print(json.dumps(dict(complete=True,exit_code=receipt['exit_code'])),flush=True)
