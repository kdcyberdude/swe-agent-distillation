"""Independent, bounded restoration of the one explicitly authorized backend."""
from datetime import datetime,timezone
import hashlib,json,socket,time
from pathlib import Path
from urllib.request import ProxyHandler,Request,build_opener
R=Path('/home/kd/Desktop/proj/gemma_swe');A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
LABEL='large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v2'
DECISION=A/'cache33_backend10_user_approval_v1.json';RECEIPT=A.parent/'gpu_queue/jobs'/LABEL/'receipt.json'
LOG=A/'cache33_backend10_restoration_v1.jsonl';READY=A/'cache33_backend10_restoration_ready_v1.json'
DEADLINE_SECONDS=2400


def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


def record(event,**fields):
    with LOG.open('a') as file:file.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),event=event,**fields),allow_nan=False)+'\n')


def api(name,payload):
    assert name in ('GetNewSession','ListBackends','ToggleBackend')
    if name=='ToggleBackend':assert payload['backend_id']==10 and payload['enabled'] is True
    request=Request('http://127.0.0.1:7801/API/'+name,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'},method='POST')
    with build_opener(ProxyHandler({})).open(request,timeout=30) as response:result=json.load(response)
    assert isinstance(result,dict) and 'error' not in result,'Managed backend API failed'
    return result


def identity(row):
    assert row['id']==10 and row['type']=='comfyui_selfstart'
    settings=row['settings'];assert str(settings['GPU_ID'])=='6'
    assert settings['StartScript']=='dlbackend/ComfyUI/main.py' and '--port 7006' in settings['ExtraArgs']
    return row


def session():
    token=api('GetNewSession',{})['session_id'];assert isinstance(token,str) and token
    return token,identity(api('ListBackends',dict(session_id=token))['10'])


def authorized():
    decision=json.loads(DECISION.read_text());proposal=decision['proposal']
    assert sha(proposal['path'])==proposal['sha256']
    assert decision['user_answer']=='Yes—pause backend 10 after its workflow, then restore it'
    assert decision['approved_backend_id']==10 and decision['approved_physical_GPU']==6
    assert decision['restore_enabled'] is True and decision['GPU_job']==LABEL
    return decision


def restore():
    # Tokens are obtained and retained only in memory, including during retries.
    for attempt in range(3):
        try:
            token,row=session()
            if not row['enabled']:
                result=api('ToggleBackend',dict(session_id=token,backend_id=10,enabled=True))
                assert result['result'] in ('Success.','No change.')
            record('reenable_requested',backend_id=10,attempt=attempt)
            began=time.monotonic()
            while time.monotonic()-began<300:
                token,row=session()
                with socket.socket() as client:
                    client.settimeout(1);listening=client.connect_ex(('127.0.0.1',7006))==0
                if row['enabled'] and row['status']=='running' and listening:
                    record('restored',backend_id=10,enabled=True,status='running',port7006_listening=True);return
                time.sleep(30)
            raise AssertionError('Backend restart not verified within300seconds')
        except Exception as error:
            record('restore_attempt_failed',attempt=attempt,error_type=type(error).__name__)
            if attempt==2:raise
            time.sleep(30)


def main():
    import os,signal
    decision=authorized();assert not READY.exists() and not LOG.exists()
    token,row=session();assert row['enabled'] is False and row['status']=='disabled'
    assert not RECEIPT.exists()
    def stop(signum,frame):raise SystemExit(signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGHUP,stop)
    began=time.monotonic()
    with READY.open('x') as file:file.write(json.dumps(dict(PID=os.getpid(),job=LABEL,decision_sha256=sha(DECISION),
        source_sha256=sha(__file__),deadline_monotonic=began+DEADLINE_SECONDS,independent_of_GPU_controller=True,session_tokens_saved=False))+'\n')
    record('armed',backend_id=10,already_disabled=True,deadline_seconds=DEADLINE_SECONDS)
    try:
        while not RECEIPT.exists() and time.monotonic()-began<DEADLINE_SECONDS:time.sleep(60)
        record('GPU_terminal_receipt' if RECEIPT.exists() else 'restoration_deadline',job=LABEL,
            GPU_exit_code=json.loads(RECEIPT.read_text())['exit_code'] if RECEIPT.exists() else None)
    finally:restore()


if __name__=='__main__':main()
