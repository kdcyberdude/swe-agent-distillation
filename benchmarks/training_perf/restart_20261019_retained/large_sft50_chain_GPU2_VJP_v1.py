"""Run the prepared single-tile successor only after the diagnostic closes cleanly."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,subprocess,sys,time
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
def ref(path):
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
began=time.monotonic();producer=A/'GPU2_wait_watcher_v1.json'
result=dict(schema='large_sft_GPU2_operation_successor_v1',complete=False,passed=False,PID=os.getpid(),
    source=ref(Path(__file__)),diagnostic_watcher=str(producer),poll_seconds=60,wait_bound_seconds=21600)
print(json.dumps(dict(PID=os.getpid(),waiting_for=str(producer),poll_seconds=60)),flush=True)
try:
    while not producer.is_file():
        assert time.monotonic()-began<21600,'Retain prepared successor; producer did not close within6hours'
        time.sleep(60)
    closed=json.loads(producer.read_text());result['producer']=ref(producer)
    assert closed['receipt']['exit_code']==0 and closed['reader_exit_code']==closed['service_analysis_exit_code']==0
    for name in ('prepare_GPU2_VJP_v1','watch_GPU2_VJP_v1'):
        source=H/'restart_20261019_retained'/('large_sft50_'+name+'.py');log=A/('GPU2_VJP_chain_'+name+'.log')
        with log.open('x') as file:
            run=subprocess.run([sys.executable,str(source)],cwd=R,stdout=file,stderr=subprocess.STDOUT,
                timeout=300 if name.startswith('prepare') else 21600)
        result[name]=dict(exit_code=run.returncode,source=ref(source),log=ref(log));assert run.returncode==0
    terminal=json.loads((A/'GPU2_VJP_watcher_v1.json').read_text())
    result.update(complete=True,passed=terminal['receipt']['exit_code']==0 and terminal['reader_exit_code']==0,
        operation_watcher=ref(A/'GPU2_VJP_watcher_v1.json'))
except BaseException as error:
    result['error']=f'{type(error).__name__}: {error}';raise
finally:
    result.update(utc=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-began)
    with (A/'GPU2_VJP_successor_chain_v1.json').open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(complete=result['complete'],passed=result['passed'],error=result.get('error'))),flush=True)
