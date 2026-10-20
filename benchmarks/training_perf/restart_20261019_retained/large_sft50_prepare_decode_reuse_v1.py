"""Bound exact decoder/weight reuse and GPU2 lookahead in the unchanged31 recipe."""
import hashlib,json,os,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_decode_reuse_model as worker,large_sft_fresh_decode_reuse_readout as reader
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with Path(p).open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def available():return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
label='large-sft50-decode-reuse-model-20261020-v1';old_label='large-sft50-async-completion-model-20261020-v1'
assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
control=queue.DEFAULT_QUEUE/'jobs'/old_label;control_plan=A/(old_label+'.plan.json');control_readout=A/'async_completion_readout_v1.json'
plan=read(control_plan);worker.parent.validate_plan(plan)
for path,digest in plan['source_sha256'].items():assert sha(path)==digest,('Control source drift',path)
embedding=A/'fresh_embedding_rows_readout_v1.json';decode=A/'decode_v4_readout_v1.json'
assert read(embedding)['passed'] and read(decode)['passed'] and read(decode)['all_decode_cost_gates_passed']
profile=queue.DEFAULT_QUEUE/'jobs/large-sft50-GPU2-current-kernel-profile-20261020-v1'
baseline=read(control/'worker/rank2.result.json');measured=read(profile/'worker/rank2.result.json')
peak=max(baseline['peak_GPU_allocated_bytes'],measured['peak_GPU_allocated_bytes'])
conditional=peak+baseline['external_KV_physical_bytes']+worker.RESIDENT_BYTES-2767757824+448*2**20
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='Retain failed32-cache OOM and all partial results; use original31 placements and exact native worker/update bytecode. Actual-v4 operation passes all65536 BF16 scale words/all16nibbles/grouped offsets/native CUDA repack/actualcheckpoint words on4090/5090; v4/current ratios.862-.919 pass original.95 cost gates. GPU2trace weight decode2.72s/11904calls warrants end-to-end validation; component gain is not MFU. Exact row release2767757824bytes/all24358656native scaled BF16 words is proven in both component and failed actual model. Reuse2312110080bytes for10 selected frozen backward matrices only onGPU2, same generation/descriptors/prepared identities/shape/readonly/stream guards; existing tested residency algorithm and release only after original final join, failures retain resources. All other ranks use same v4 decoder without retention. Enable existing one-layer host-field lookahead ONLY GPU2 after memory recovery; original owning copy streams/event joins/cursors/leases/integer decodes/root math unchanged. Original31GPU_MLP sites/global47 stay exact, fullGPU5head stays262144x5376. Conditional bound uses actual maxallocated +externalKV +all10BF16matrices -only actual rowrelease +192MiBlookahead and256MiBextra scratch, below original22GiB; reservations remain unqualified. No arithmetic/precision/objective/nativeAVG6/clip/Adam/adapters/finite/SHA/18files/880replica/packet-observer change. Targeted CPU source inverses, original binding bytecode, real recomposed weight guards/caps/release/failure retention, actual GPU2-only lookahead binding, execution-error restoration and reader wiring pass. Cheap checks cannot prove model live memory/copy overlap/CPU saved dispatch; admit one720worker780controller810queue164trainer/176queueRAM/26CPU2math/two-update original22/28GiBcap pilot. Require all18 actual gradient words and880endpointwords exact to already short-quality-paired async control. Do not automatically run600; strict graphics owner remains unresolved and short speed must be reviewed. No CUPTI/full frozen exports. Append FIFO/quiet60s receipt watcher.'
memory=A/'decode_reuse_memory_review_v1.json';write(memory,dict(control_plan=ref(control_plan),embedding_operation=ref(embedding),decode_operation=ref(decode),
    selected_stems=list(worker.SELECTED),resident_bytes=worker.RESIDENT_BYTES,embedding_release_bytes=2767757824,
    baseline_peak_allocated_bytes=peak,external_KV_bytes=baseline['external_KV_physical_bytes'],lookahead_allowance_bytes=192*2**20,
    scratch_allowance_bytes=256*2**20,conditional_live_bytes=conditional,GPU2_cap_bytes=22*2**30,actual_model_memory_qualified=False,decision=why))
assert conditional<22*2**30
cost=A/'decode_reuse_cost_review_v1.json';write(cost,dict(decision=why,control_readout=ref(control_readout),memory_review=ref(memory),
    prior_failure=ref(A/'first_principles_review_v165.json'),CPU_tests='13passed0.34s;3additional_binding/reader_checks_passed0.33s;16unique',
    worker_seconds=720,controller_seconds=780,queue_seconds=810,trainer_host_GiB=164,CPU_threads=26,math_threads=2,MFU_qualified=False))
paths={archive,Path(worker.__file__),Path(reader.__file__),cost,memory,control_plan,control_readout,control/'job.json',control/'receipt.json',embedding,decode,
    H/'test_large_sft_fresh_decode_reuse.py',H/'restart_20261019_retained/large_sft50_watch_decode_reuse_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        p=Path(name).absolute()
        if p.is_file() and p.suffix=='.py' and p.is_relative_to(R) and not p.is_relative_to(R/'benchmarks/.venv'):paths.add(p)
sources={**plan['source_sha256'],**read(embedding)['source_sha256'],**{str(p):sha(p) for p in paths}}
path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan.update(schema='large_sft_fresh_decode_reuse_plan_v1',job_label=label,plan_path=str(path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),
    artifact_directory=str(A/label),source_sha256=sources,decision=why,reuse_control_plan=ref(control_plan),reuse_control_readout=ref(control_readout),
    embedding_rows_operation=ref(embedding),decode_v4_operation=ref(decode),decode_reuse_memory_review=ref(memory))
worker.validate_plan(plan);write(path,plan)
job=read(control/'job.json');job.update(label=label,decision=why,source_sha256={**sources,str(path):sha(path)})
job['command']=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}']
queue.validate(job);write(manifest,job)
began=time.monotonic();print(json.dumps(dict(preparer_PID=os.getpid(),label=label,poll_seconds=60)),flush=True)
while available()<180*2**30:
    assert time.monotonic()-began<1800,'Prepared pilot retained; admission RAM guard did not clear'
    time.sleep(60)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
admission=A/'decode_reuse_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=available(),disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available()>=180*2**30 and shutil.disk_usage(A).free>=16*2**30
preflight=A/'decode_reuse_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),memory_review=ref(memory),MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_watch_decode_reuse_v1.py')],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect retained GPU/reader failure; do not repeat successful GPU work'
