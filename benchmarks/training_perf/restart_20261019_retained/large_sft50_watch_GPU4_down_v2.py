"""Quiet capture close; admit its operation successor only after all checks."""
from pathlib import Path
from datetime import datetime,timezone
import json,os,subprocess,sys,time
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
D=A.parent/'gpu_queue/jobs/large-sft50-GPU4-down-capture-20261019-v2'
began=time.monotonic();print(json.dumps(dict(PID=os.getpid(),job=D.name,poll_seconds=60)),flush=True)
while not (D/'receipt.json').is_file():time.sleep(60)
receipt=json.loads((D/'receipt.json').read_text());code=None
if receipt['exit_code']==0 and receipt['reason']=='completed':
    with (A/'GPU4_down_capture_reader_v2.log').open('x') as file:
        run=subprocess.run(['uv','run','--no-project','--python','/home/kd/anaconda3/bin/python','python',str(H/'large_sft_fresh_GPU4_down_readout.py'),
            '--closed',str(D),'--output',str(A/'GPU4_down_capture_readout_v2.json')],cwd=R,stdout=file,stderr=subprocess.STDOUT,timeout=180)
    code=run.returncode
sys.path.insert(0,str(H));import gpu_queue as queue
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
with (A/'GPU4_down_capture_completion_v2.json').open('x') as file:file.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners),indent=2)+'\n')
with (A/'GPU4_down_capture_watcher_v2.json').open('x') as file:file.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),receipt=receipt,watcher_seconds=time.monotonic()-began,reader_exit_code=code),indent=2)+'\n')
print(json.dumps(dict(complete=True,GPU_exit_code=receipt['exit_code'],reader_exit_code=code)),flush=True)
if receipt['exit_code']==0 and code==0:
    run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_prepare_GPU4_down_operation_v2.py')],cwd=R,timeout=21600)
    assert run.returncode==0,'Inspect retained operation successor; never repeat a successful capture for a CPU failure'
