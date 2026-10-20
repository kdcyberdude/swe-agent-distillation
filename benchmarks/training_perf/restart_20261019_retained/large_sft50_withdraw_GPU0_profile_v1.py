"""Withdraw only our unlaunched diagnostic, preserving its immutable snapshots."""
from datetime import datetime,timezone
import hashlib,json,os,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue'
label='large-sft50-GPU0-packet-profile-20261020-v1';D=Q/'jobs'/label;pause=Q/'PAUSED'
def read(p):return json.loads(Path(p).read_text())
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
job=read(D/'job.json');assert job['label']==label and not (D/'launch.json').exists() and not (D/'receipt.json').exists()
original=R/'benchmarks/training_perf/large_sft_fresh_GPU0_packet_profile.py';digest=job['source_sha256'][str(original)]
assert ref(D/'sources'/digest)['sha256']==digest==ref(original)['sha256']
reason='CPU review found capture_open is not initialized by the current native cache. Withdraw before GPU admission; explicitly initialize and close our own warm-only flag and add a real-constructor regression. Preserve all v1 job/plan/source bytes. Do not restart any existing worker or change other queue entries.'
began=time.time_ns();token=json.dumps(dict(owner_PID=os.getpid(),label=label,reason=reason))+'\n';owned=False;stamp=None
result=dict(source=ref(archive),label=label,job=ref(D/'job.json'),reason=reason,other_jobs_modified=False,GPU6_modified=False)
try:
    try:
        with pause.open('x') as file:file.write(token)
        owned=True;stamp=pause.stat().st_mtime_ns
    except FileExistsError:pass
    deadline=time.monotonic()+30
    while True:
        status=read(Q/'status.json');pid=status['daemon_pid']
        assert b'gpu_queue.py' in Path('/proc',str(pid),'cmdline').read_bytes(),'Queue daemon identity must be live'
        if status['paused'] and (Q/'status.json').stat().st_mtime_ns>=began:break
        assert time.monotonic()<deadline,'No dispatcher pause acknowledgement; do not touch a ready entry'
        time.sleep(1)
    assert not (D/'launch.json').exists() and label not in status['running'],'Job already launched; preserve live sources and use a new version instead'
    ready=[path for path in (Q/'ready').glob('*.json') if read(path).get('label')==label]
    assert len(ready)==1 and read(ready[0])==job
    ready[0].rename(D/'withdrawn-ready.json')
    receipt=dict(label=label,finished_utc=datetime.now(timezone.utc).isoformat(),exit_code=125,reason='withdrawn_before_admission',
        timed_out=False,wall_seconds=0,command=job['command'],gpus=job['gpus'],worker_launched=False,GPU_work_started=False,detail=reason)
    temporary=D/'withdrawal-receipt.tmp'
    with temporary.open('x') as file:file.write(json.dumps(receipt,indent=2)+'\n')
    os.link(temporary,D/'receipt.json');temporary.unlink()
    with (Q/'events.jsonl').open('a') as file:file.write(json.dumps(dict(utc=receipt['finished_utc'],event='job_withdrawn_before_admission',label=label,detail=reason))+'\n')
    result.update(withdrawn=True,receipt=ref(D/'receipt.json'),all_original_sources_retained=True)
finally:
    if owned and pause.exists() and pause.read_text()==token and pause.stat().st_mtime_ns==stamp:
        pause.unlink();result['own_temporary_dispatch_pause_removed']=True
    else:result['own_temporary_dispatch_pause_removed']=False
    result['seconds']=(time.time_ns()-began)/1e9
    with (A/'GPU0_packet_profile_withdrawal_v1.json').open('x') as file:file.write(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
