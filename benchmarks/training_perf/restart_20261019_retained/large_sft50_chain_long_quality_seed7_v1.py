"""Quiet bounded successor chain; no native cost before a closed candidate."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
PRODUCER=2704788
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
def read(p):return json.loads(Path(p).read_text())
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def ticks(pid):return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
watch=A/'async_sustained_seed7_watcher_v1.json';candidate=Q/'large-sft50-async-sustained-seed7-20261020-v1'
producer_ticks=ticks(PRODUCER) if Path(f'/proc/{PRODUCER}').exists() else None
if not watch.exists() and not (candidate/'job.json').exists():
    assert producer_ticks is not None and b'large_sft50_prepare_async_sustained_seed7_v1.py' in Path(f'/proc/{PRODUCER}/cmdline').read_bytes()
start=time.monotonic();state=dict(schema='large_sft_long_quality_chain_v1',chain_PID=os.getpid(),producer_PID=PRODUCER,
    producer_start_ticks=producer_ticks,source=ref(archive),poll_seconds=60,total_wait_bound_seconds=21600,
    native_control_started=False,candidate_evaluation_started=False,MFU_qualified=False,training_quality_qualified=False)
write(A/'long_quality_chain_seed7_start_v1.json',state)
print(json.dumps(dict(chain_PID=os.getpid(),producer_PID=PRODUCER,poll_seconds=60)),flush=True)
try:
    while not watch.exists():
        assert time.monotonic()-start<7200,'Candidate watcher did not close within bounded wait'
        receipt=candidate/'receipt.json'
        if receipt.exists():assert read(receipt)['exit_code']==0,'Candidate GPU failure retained; no native control admitted'
        if not (candidate/'job.json').exists():
            assert Path(f'/proc/{PRODUCER}').exists() and ticks(PRODUCER)==producer_ticks,'Admission preparer ended before enqueue; inspect original terminal output'
        time.sleep(60)
    closed=read(watch);assert closed['receipt']['exit_code']==0 and closed['reader_exit_code']==0,'Candidate closure failed; inspect retained evidence without GPU repeat'
    proof=read(A/'async_sustained_seed7_readout_v1.json')
    assert proof['passed'] and proof['actual_GPU_execution_source_and_all_update_diagnostics_verified'] and proof['seed']==7 and proof['updates'] in (12,13)
    state['candidate']=ref(A/'async_sustained_seed7_readout_v1.json')
    native=subprocess.Popen([sys.executable,str(H/'restart_20261019_retained/large_sft50_prepare_native_long_seed7_v1.py')],cwd=R)
    state['native_control_started']=True;state['native_preparer_PID']=native.pid
    native_job=Q/'large-sft50-native-long-quality-seed7-20261020-v1';admitting=time.monotonic()
    while not (native_job/'job.json').exists():
        assert native.poll() is None,'Native preparation ended before enqueue; inspect retained first failure'
        assert time.monotonic()-admitting<2100,'Native resource admission did not close within bounded wait'
        time.sleep(60)
    evaluation=subprocess.Popen([sys.executable,str(H/'restart_20261019_retained/large_sft50_prepare_long_eval_seed7_v1.py')],cwd=R)
    state['candidate_evaluation_started']=True;state['evaluation_preparer_PID']=evaluation.pid
    for name,process in [('native',native),('evaluation',evaluation)]:
        state[name+'_preparer_exit_code']=process.wait(timeout=max(1,21600-(time.monotonic()-start)))
        assert state[name+'_preparer_exit_code']==0,('Inspect retained terminal GPU/CPU reader; do not repeat successful GPU work',name)
    score=read(A/'long_eval_seed7_readout_v1.json');state['quality_pair']=ref(A/'long_eval_seed7_readout_v1.json')
    state['single_seed_longer_quality_passed']=score['longer_heldout_endpoint_passed'];state['complete']=True
except BaseException as error:
    state.update(complete=False,error=f'{type(error).__name__}: {error}')
    raise
finally:
    state['wall_seconds']=time.monotonic()-start;write(A/'long_quality_chain_seed7_terminal_v1.json',state)
    print(json.dumps(dict(complete=state['complete'],error=state.get('error'),single_seed_quality_passed=state.get('single_seed_longer_quality_passed'))),flush=True)
