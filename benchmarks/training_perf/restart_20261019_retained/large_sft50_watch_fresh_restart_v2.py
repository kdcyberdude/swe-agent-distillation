"""Quiet terminal watcher; only a passing screen may queue decoder proofs."""
from pathlib import Path
from datetime import datetime,timezone
import json,os,subprocess,sys,time
R=Path('/home/kd/Desktop/proj/gemma_swe');A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
D=A.parent/'gpu_queue/jobs/large-sft50-local-range-fresh-restart-20261019-v2'
began=time.monotonic();print(json.dumps(dict(watcher_pid=os.getpid(),job=D.name,interval_seconds=60)),flush=True)
while not (D/'receipt.json').is_file():time.sleep(60)
receipt=json.loads((D/'receipt.json').read_text())
result=dict(utc=datetime.now(timezone.utc).isoformat(),receipt=receipt,watcher_seconds=time.monotonic()-began,reader_exit_code=None,decoder_enqueue_exit_code=None)
def run(script,python,log):
    with log.open('x') as file:
        return subprocess.run(['uv','run','--no-project','--python',python,'python',script],cwd=R,stdout=file,stderr=subprocess.STDOUT,timeout=120).returncode
if receipt.get('exit_code')==0 and receipt['reason']=='completed':
    result['reader_exit_code']=run('/tmp/large_sft50_read_fresh_range_restart_v2.py','/home/kd/anaconda3/bin/python',A/'local_range_fresh_restart_reader_v2.log')
    if result['reader_exit_code']==0:
        screened=json.loads((A/'local_range_fresh_restart_operation_readout_v2.json').read_text())
        if screened['complete'] and not screened['early_cost_rejected']:
            result['decoder_enqueue_exit_code']=run('/tmp/large_sft50_prepare_fresh_decoders_v2.py',str(R/'benchmarks/.venv/bin/python'),A/'local_range_fresh_decoder_prepare_v2.log')
if result['decoder_enqueue_exit_code']==0:
    completion=json.loads((A/'local_range_fresh_decoders_admission_v1.json').read_text())
    completion['scope']='Shared completion/admission boundary: completed attention screen then bounded decoder successor; one actual owner/lease and queue check.'
else:
    sys.path.insert(0,str(R));from benchmarks.training_perf import gpu_queue as queue
    completion=dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=json.loads(subprocess.check_output([sys.executable,str(R/'benchmarks/training_perf/gpu_queue.py'),'status'],text=True)),actual_owners_and_leases=queue.sample(queue.LAB))
with (A/'local_range_fresh_restart_completion_v2.json').open('x') as file:file.write(json.dumps(completion,indent=2)+'\n')
with (A/'local_range_fresh_restart_watcher_v2.json').open('x') as file:file.write(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(finished=True,job_exit_code=receipt.get('exit_code'),reader_exit_code=result['reader_exit_code'],decoder_enqueue_exit_code=result['decoder_enqueue_exit_code'])),flush=True)
