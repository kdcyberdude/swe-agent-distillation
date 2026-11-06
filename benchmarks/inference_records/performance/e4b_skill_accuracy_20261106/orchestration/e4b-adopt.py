from pathlib import Path
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time

STATE=Path('/alex/gemma_swe_artifacts/e4b_skill_accuracy_20261106')
ROOT=Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
pid=int(sys.argv[1]);name=sys.argv[2];identifier=sys.argv[3];submission=Path(sys.argv[4])
run=STATE/name
command=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
assert str(run).encode() in command and b'single_gpu.py' in b' '.join(command)
assert os.getpgid(pid)==pid
status_path=Path(f'/proc/{pid}/stat')
start_ticks=status_path.read_text().split(')',1)[1].split()[19]
def alive():
    try:fields=status_path.read_text().split(')',1)[1].split()
    except FileNotFoundError:return False
    return fields[19]==start_ticks and fields[0] not in ['Z','X']
def wait_until_exit(seconds):
    deadline=time.monotonic()+seconds
    while alive() and time.monotonic()<deadline:time.sleep(1)
    return not alive()
started=dt.datetime.now(dt.timezone.utc).isoformat()
receipt=dict(reason='Management sessions exited143; original inference driver continues with unchanged source/settings. No duplicate GPU run started.',driver_pid=pid,manager_pid=os.getpid(),adopted_at=started,deadline_seconds_from_adoption=2100)
(run/'controller_recovery.json').write_text(json.dumps(receipt,indent=2)+'\n')
log_path=STATE/'experiment-log.yaml';log=json.loads(log_path.read_text());log['run_state']['pending_waits']=[dict(kind='adopted_attached_process',pid=os.getpid(),driver_pid=pid,run=name,result_location=str(STATE/(name+'.metrics.json')),on_arrival='Recover readout from same closed inference run and persist CP3')];log.setdefault('controller_recoveries',[]).append(receipt);log_path.write_text(json.dumps(log,indent=2)+'\n')
def terminate():
    if not alive():return
    os.killpg(pid,signal.SIGTERM)
    if not wait_until_exit(100):os.killpg(pid,signal.SIGKILL)
def interrupted(signum,frame):raise KeyboardInterrupt
signal.signal(signal.SIGTERM,interrupted)
try:
    if not wait_until_exit(2100):terminate();raise TimeoutError('Adopted bounded driver deadline reached')
except BaseException:
    if alive():terminate()
    raise
assert json.loads((run/'completion.json').read_text())['complete']
metrics=STATE/(name+'.metrics.json')
args=[sys.executable,str(ROOT/'benchmarks/official_adk/skill_accuracy.py'),'readout','--run',str(run),'--split',str(ROOT/'benchmarks/official_adk/skill_eval/split.json'),'--partition','development','--repository','/home/kd/Desktop/proj/gemma_swe','--scoring-mask',str(ROOT/'benchmarks/official_adk/skill_eval/scoring-mask.json'),'--output',str(metrics)]
with (STATE/'logs'/(name+'.recovered-readout.stdout')).open('x') as stream:subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT,check=True)
data=json.loads(metrics.read_text());(run/'result.yaml').write_text(json.dumps(data,indent=2)+'\n')
receipt['completed_at']=dt.datetime.now(dt.timezone.utc).isoformat();receipt['metrics_recovered_from_original_run']=True;(run/'controller_recovery.json').write_text(json.dumps(receipt,indent=2)+'\n')
subprocess.run([sys.executable,'/tmp/e4b-skills-run.py','record',identifier,name,str(submission)],cwd=ROOT,check=True)
