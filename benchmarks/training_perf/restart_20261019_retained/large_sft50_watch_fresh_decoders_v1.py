"""Quiet receipt-only watcher for the bounded two-card decoder proof."""
from pathlib import Path
from datetime import datetime,timezone
import json,os,subprocess,sys,time
R=Path('/home/kd/Desktop/proj/gemma_swe');A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
D=A.parent/'gpu_queue/jobs/large-sft50-local-range-fresh-decoders-20261019-v1'
began=time.monotonic();print(json.dumps(dict(watcher_pid=os.getpid(),job=D.name,interval_seconds=60)),flush=True)
while not (D/'receipt.json').is_file():time.sleep(60)
receipt=json.loads((D/'receipt.json').read_text());result=dict(utc=datetime.now(timezone.utc).isoformat(),receipt=receipt,watcher_seconds=time.monotonic()-began,reader_exit_code=None)
if receipt.get('exit_code')==0 and receipt['reason']=='completed':
    with (A/'local_range_fresh_decoders_reader_v1.log').open('x') as file:
        p=subprocess.run(['uv','run','--no-project','--python','/home/kd/anaconda3/bin/python','python',str(R/'benchmarks/training_perf/large_sft_local_range_qualification_readout.py'),
            '--closed',str(D),'--output',str(A/'local_range_fresh_decoders_readout_v1.json')],cwd=R,stdout=file,stderr=subprocess.STDOUT,timeout=120)
    result['reader_exit_code']=p.returncode
sys.path.insert(0,str(R));from benchmarks.training_perf import gpu_queue as queue
completion=dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=json.loads(subprocess.check_output([sys.executable,str(R/'benchmarks/training_perf/gpu_queue.py'),'status'],text=True)),actual_owners_and_leases=queue.sample(queue.LAB))
with (A/'local_range_fresh_decoders_completion_v1.json').open('x') as file:file.write(json.dumps(completion,indent=2)+'\n')
with (A/'local_range_fresh_decoders_watcher_v1.json').open('x') as file:file.write(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(finished=True,job_exit_code=receipt.get('exit_code'),reader_exit_code=result['reader_exit_code'])),flush=True)
