"""Bound one focused GPU0 trace plus actual warm inputs on the best closed recipe."""
import hashlib,json,os,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_GPU0_packet_profile as worker,large_sft_fresh_GPU0_packet_profile_readout as reader
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with Path(p).open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def available():return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
label='large-sft50-GPU0-packet-profile-20261020-v2';old_label='large-sft50-decode-reuse-model-20261020-v1'
assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
control=queue.DEFAULT_QUEUE/'jobs'/old_label;control_plan=A/(old_label+'.plan.json');control_readout=A/'decode_reuse_readout_v1.json'
plan=read(control_plan);worker.parent.validate_plan(plan)
for path,digest in plan['source_sha256'].items():assert sha(path)==digest,('Control source drift',path)
proof=read(control_readout);expanded=read(A/'decode_expand_readout_v1.json')
assert proof['passed'] and proof['all18_owned_gradient_words_exact'] and proof['all880_endpoint_words_exact']
assert expanded['passed'] and expanded['measured_loop_MFU_percent']<proof['measured_loop_MFU_percent']
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='V1 diagnostic was intentionally interrupted after review found its missing capture flag; all six old workers are dead, immutable source snapshots and the controller stop receipt are retained. The new real-constructor test first failed on the absent flag, then six targeted checks passed in1.72s after explicitly initializing/closing our own warm-only capture lifecycle. No actual successful trace or target-input proof is being repeated. Expanded frozen storage/all-rank host-prefetch fits and preserves all18gradients/880states but50.68855MFUdoesnotimprovebest50.79468. GPU0 packet sums remain47.779s vsGPU4 47.585s; these include enqueue/waits, so do not assume native GEMM, memory bandwidth or CPU is the cause. Cheapest missing evidence is targeted actualGPU0kernel costs and actualtarget incoming derivatives before any native-GEMM arithmetic change. Use best current50.79468 recipe, not promoted expanded storage. Same original worker/update bytecode,31GPU_MLP sites/global47/v4decoder/GPU2ten-matrix retention+exact row release+GPU2onlylookahead/all220adapters/objective/nativeAVG6/clip/Adam/finite/SHA/18files/880replicas/packetobserver. One rank0Profiler: bothCPU/CUDAoffoutside8doc2forward+8backward packets at24576..31744, including468-rowtail; device joins bracket successful selected operations, no added post-failure join/profiler-stop wait. Source-supported dynamicCPU/CUDAtoggle, noshapes/stacks/memory/FLOP refs;512MiBtracecap. Capture26actual GPU0full1024BF16 gate/up/globalQ derivativeinputs on warmup only, finite/nonzero/shape/source strides/descriptor/hash/runtime packet identity, no frozen weights. 26files about1.05GiB disk; atmostone44MiBCPUinputlive, allow2GiB profiler host overhead against observed157.742GiB vs original164GiB. Old entire-update trace nearlyhit164host, so do not duplicate it on12-layer GPU0. Six CPUchecks1.72s cover actual wire-up,16CPU+CUDAwindows/success joins/failure cleanup/hookrestore/warm-onlycapture/unchangednative result/recipe/caps. Reader retains original all18gradient/all880stateword checks. This instrumented job cannot promote MFU, counters or quality. Original720worker780controller810queue164trainer/176queueRAM/26CPU2math/22-28GiBcaps/all0-5exclusive/no6. Cheap source/CPU controls cannot identify actual native kernel mix or provide the target GPU0inputs for fixed FP64 testing. No another600 yet. FIFO/quiet60s own receipt wait; only admission/completion GPU sensing.'
cost=A/'GPU0_packet_profile_cost_review_v2.json';write(cost,dict(decision=why,control_readout=ref(control_readout),review=ref(A/'first_principles_review_v168.json'),
    worker_seconds=720,controller_seconds=780,queue_seconds=810,trainer_host_GiB=164,CPU_threads=26,math_threads=2,
    trace_max_bytes=512*2**20,capture_cases=26,CPU_tests='6passed1.72s',historical_unique_CPU_tests=1260,policy=worker.POLICY,
    primary_source='https://raw.githubusercontent.com/pytorch/pytorch/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/profiler/profiler.py',MFU_qualified=False,performance_promotion_allowed=False))
paths={archive,Path(worker.__file__),Path(reader.__file__),cost,control_plan,control_readout,control/'job.json',control/'receipt.json',
    A/'decode_expand_readout_v1.json',A/'first_principles_review_v168.json',H/'test_large_sft_fresh_GPU0_packet_profile.py',H/'test_large_sft_fresh_GPU0_capture_lifecycle.py',A/'GPU0_capture_lifecycle_CPU_v1.log',A/'GPU0_capture_lifecycle_CPU_v2.log'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        p=Path(name).absolute()
        if p.is_file() and p.suffix=='.py' and p.is_relative_to(R) and not p.is_relative_to(R/'benchmarks/.venv'):paths.add(p)
sources={**plan['source_sha256'],**{str(p):sha(p) for p in paths}};path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan.update(schema='large_sft_fresh_GPU0_packet_profile_plan_v1',job_label=label,plan_path=str(path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),
    artifact_directory=str(A/label),source_sha256=sources,decision=why,GPU0_profile_control_plan=ref(control_plan),GPU0_profile_control_readout=ref(control_readout),
    GPU0_partial_profile_policy=worker.POLICY,capture_actual_GPU0_VJP_incomings=True)
worker.validate_plan(plan);write(path,plan)
job=read(control/'job.json');job.update(label=label,decision=why,source_sha256={**sources,str(path):sha(path)})
job['command']=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}']
queue.validate(job);write(manifest,job);began=time.monotonic()
print(json.dumps(dict(preparer_PID=os.getpid(),label=label,poll_seconds=60)),flush=True)
while available()<180*2**30:
    assert time.monotonic()-began<1800,'Prepared profile retained; admission RAM guard did not clear'
    time.sleep(60)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
admission=A/'GPU0_packet_profile_admission_v2.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=available(),disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available()>=180*2**30 and shutil.disk_usage(A).free>=16*2**30
preflight=A/'GPU0_packet_profile_preflight_v2.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),performance_promotion_allowed=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
D=queue.DEFAULT_QUEUE/'jobs'/label
while not (D/'receipt.json').is_file():
    assert time.monotonic()-began<21600,'Receipt wait reached six-hour bound; retained job is not restarted'
    time.sleep(60)
receipt=read(D/'receipt.json');code=None
if receipt['exit_code']==0 and receipt['reason']=='completed':
    with (A/'GPU0_packet_profile_reader_v2.log').open('x') as file:
        code=subprocess.run(['uv','run','--no-project','--python','/home/kd/anaconda3/bin/python','python',str(H/'large_sft_fresh_GPU0_packet_profile_readout.py'),
            '--closed',str(D),'--output',str(A/'GPU0_packet_profile_readout_v2.json')],cwd=R,stdout=file,stderr=subprocess.STDOUT,timeout=180).returncode
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=None;sensing_error=None
try:owners=queue.sample(queue.LAB)
except Exception as error:sensing_error=f'{type(error).__name__}: {error}'
write(A/'GPU0_packet_profile_completion_v2.json',dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,sensing_error=sensing_error))
write(A/'GPU0_packet_profile_watcher_v2.json',dict(receipt=receipt,reader_exit_code=code))
print(json.dumps(dict(complete=True,GPU_exit_code=receipt['exit_code'],reader_exit_code=code)),flush=True)
