"""Root-only60s CPU consumer of the installed isolated venv; no GPU or downloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='baseline32k-unsloth-'
PREP=HERE/(PREFIX+'CPU-compatibility-PREP-v1.json')
RECEIPT=HERE/(PREFIX+'CPU-compatibility-controller-v1.json')
KEEPER='gemma-swe-unsloth-cpu-reference-v1'
INSIDE='/env/receipts/CPU-compatibility-v1.json'
PIDFILE='/env/receipts/CPU-compatibility-v1-process.json'

def read(path):
    path=Path(path)
    if path.stat().st_size>2**20:raise ValueError('Compact metadata only')
    return json.loads(path.read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')

def run():
    began=time.monotonic();deadline=began+60
    assert os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert not RECEIPT.exists();plan=read(PREP)
    assert plan['default_off'] and not plan['dispatch_allowed']
    for name,digest in plan['source_sha256'].items():assert sha(name)==digest,name
    after=read(plan['after_controlled_cycle_receipt'])
    assert after['finished_utc'],'Actual task47 closure required; source preparation is not runtime authority'
    status=read(ROOT/'benchmarks/results/training_perf/gpu_queue/status.json')
    assert not status['paused'] and not status['orphaned_jobs']
    for label in status['running']+status['pending']:
        assert read(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'job.json')['kind']=='diagnostic', 'Controlled performance must remain held'
    runtime=read(plan['installed_runtime']['path'])
    inspected=json.loads(subprocess.check_output(['docker','inspect',KEEPER],text=True,timeout=5))[0]
    config=inspected['HostConfig']
    assert inspected['Id']==runtime['container_id'] and inspected['State']['Running']
    assert config['Runtime']=='runc' and config['CpusetCpus']=='44' and not config.get('Devices') and not config.get('DeviceRequests')
    assert config['Memory']==config['MemorySwap']==16*2**30 and inspected['Mounts']==runtime['mounts']
    source=Path(plan['worker']['path']).read_text()
    # The container parent records an exact PID/start identity before waiting.
    code='''import hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
source=sys.stdin.buffer.read(65537);assert len(source)<=65536
assert hashlib.sha256(source).hexdigest()==os.environ['CPU_COMPATIBILITY_SOURCE_SHA256']
p=Path('/env/receipts/CPU-compatibility-v1-process.json');assert not p.exists()
child=subprocess.Popen([sys.executable,'-B','-c',source.decode(),'--inside'],start_new_session=True)
start=Path('/proc/'+str(child.pid)+'/stat').read_text().rsplit(')',1)[1].split()[19]
p.write_text(json.dumps(dict(PID=child.pid,start=start,parent_PID=os.getpid())))
try:status=child.wait(timeout=45)
except BaseException:
    try:os.killpg(child.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    status=child.wait(timeout=2)
finally:p.unlink(missing_ok=True)
raise SystemExit(status)
'''
    environment=['BASELINE32K_UNSLOTH_CPU_CHECK_ROOT_ALLOWED=1','CUDA_VISIBLE_DEVICES=',
        'NVIDIA_VISIBLE_DEVICES=void','HF_HUB_OFFLINE=1','HF_DATASETS_OFFLINE=1','TRANSFORMERS_OFFLINE=1',
        'PYTHONDONTWRITEBYTECODE=1','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
        'CPU_COMPATIBILITY_SOURCE_SHA256='+plan['worker']['sha256']]
    command=['docker','exec','-i']
    for value in environment:command.extend(['-e',value])
    command.extend([KEEPER,'/env/venv/bin/python','-B','-c',code])
    result=dict(passed=False,source_sha256=sha(__file__),PREP_sha256=sha(PREP),
        worker=plan['worker'],command=command,container_id=inspected['Id'],hard_keeper_cgroup_bytes=16*2**30,
        observed_worker_RSS_limit_bytes=2**30,deadline_seconds=60,explicit_GPU_calls=0,model_dataset_downloads=0)
    process=None
    def interrupted(signum,*_):raise InterruptedError('Root CPU controller signal '+str(signum))
    previous={s:signal.signal(s,interrupted) for s in (signal.SIGTERM,signal.SIGINT)}
    try:
        process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
        result['owned_Docker_exec_PID']=process.pid
        stdout,stderr=process.communicate(source.encode(),timeout=max(.001,began+48-time.monotonic()))
        assert len(stdout)+len(stderr)<=2**20,'Bounded import diagnostics'
        result.update(exit_code=process.returncode,stdout=stdout.decode(errors='replace'),stderr=stderr.decode(errors='replace'))
    except BaseException as error:result['error']=type(error).__name__+': '+str(error)[:4096]
    finally:
        for s,handler in previous.items():signal.signal(s,handler)
        if process is not None and process.poll() is None:
            os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=max(.001,min(2,deadline-time.monotonic())))
        cleanup='''import json,os,signal
from pathlib import Path
p=Path('/env/receipts/CPU-compatibility-v1-process.json')
if p.exists():
    r=json.loads(p.read_text());s=Path('/proc/'+str(r['PID'])+'/stat')
    if s.exists() and s.read_text().rsplit(')',1)[1].split()[19]==r['start']:
        os.killpg(r['PID'],signal.SIGKILL)
    p.unlink(missing_ok=True)
'''
        try:
            cleaned=subprocess.run(['docker','exec',KEEPER,'/usr/bin/python3','-c',cleanup],capture_output=True,timeout=max(.001,min(5,deadline-time.monotonic())))
            result['cleanup_exit_code']=cleaned.returncode
            captured=subprocess.run(['docker','exec',KEEPER,'/usr/bin/python3','-c',
                "from pathlib import Path;import sys;p=Path('"+INSIDE+"');r=p.read_bytes();assert len(r)<=2**20;sys.stdout.buffer.write(r)"],capture_output=True,timeout=max(.001,min(5,deadline-time.monotonic())))
            result['receipt_capture_exit_code']=captured.returncode
            if captured.returncode==0:
                assert len(captured.stdout)<=2**20
                result['inside_receipt']=json.loads(captured.stdout);result['inside_receipt_sha256']=hashlib.sha256(captured.stdout).hexdigest()
                result['passed']=result.get('exit_code')==0 and cleaned.returncode==0 and result['inside_receipt']['closed'] and result['inside_receipt']['passed']
        except BaseException as error:result['cleanup_or_capture_error']=type(error).__name__+': '+str(error)[:4096]
        result['seconds']=time.monotonic()-began;write(RECEIPT,result)
    print(json.dumps(dict(passed=result['passed'],receipt=str(RECEIPT),seconds=result['seconds'])))
    return 0 if result['passed'] else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    if parser.parse_args().run:raise SystemExit(run())
    print('{"default_off":true,"framework_imports":0,"Docker_calls":0,"GPU_calls":0}')
