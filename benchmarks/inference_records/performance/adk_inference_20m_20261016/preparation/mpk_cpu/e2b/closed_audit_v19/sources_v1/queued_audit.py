"""CPU queue adapter: wait only for parent receipt, then run pinned V19 audit.

No queue submission, GPU/runtime import, telemetry or GPU successor exists here.
"""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
AUDITOR=Path(__file__).resolve().parents[1]/'closed_audit_v19/audit.py'
AUDITOR_SHA='749b83105d10084c59c88d87e89cfa14437421943a08816301d1b2ec5444a3d3'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,row):Path(path).write_text(json.dumps(row,indent=2)+'\n')
def wait_for_terminal(receipt,timeout=720,interval=1.,*,clock=time.monotonic,sleep=time.sleep,read=None):
    """The sole polled file is this exact parent receipt; no worker discovery."""
    if not 0<timeout<=720 or not .05<=interval<=1:raise ValueError('bounded receipt polling required')
    receipt=Path(receipt);read=read or (lambda p:p.read_text());start=clock();attempts=0;last_error=None
    while True:
        attempts+=1
        try:
            raw=read(receipt);row=json.loads(raw)
            if isinstance(row,dict) and isinstance(row.get('finished_utc'),str) and row['finished_utc'] and type(row.get('exit_code')) is int:
                return {'receipt':row,'receipt_raw_sha256':hashlib.sha256(raw.encode()).hexdigest(),'poll_attempts':attempts,'wait_seconds':clock()-start,'terminal':True}
            last_error='parent receipt lacks terminal finished_utc/integer exit_code'
        except (FileNotFoundError,json.JSONDecodeError,OSError) as error:
            last_error=type(error).__name__+': '+str(error)
        remaining=timeout-(clock()-start)
        if remaining<=0:return {'terminal':False,'poll_attempts':attempts,'wait_seconds':clock()-start,'last_error':last_error}
        sleep(min(interval,remaining))

def run(args,*,wait=wait_for_terminal,execute=subprocess.run):
    output=Path(args.output_dir);output.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,'-B',str(args.auditor),'--input-dir',str(args.input_dir),'--spec',str(args.spec),'--spec-sha256',args.spec_sha256,'--queue-receipt',str(args.parent_receipt),'--output',str(output/'closed_audit.json')]
    provenance={'scope':'CPU-only receipt wait and pinned V19 closed audit; no GPU or successor','adapter_sha256':sha(Path(__file__)),'auditor':str(args.auditor),'auditor_expected_sha256':args.auditor_sha256,'command':command,'parent_receipt':str(args.parent_receipt),'parent_label':args.parent_label,'wait_timeout_seconds':args.wait_seconds,'poll_interval_seconds':args.poll_interval,'audit_timeout_seconds':args.audit_seconds,'inherited_CPU_affinity':'queue controlled; adapter does not change it','GPU_environment':'CUDA_VISIBLE_DEVICES cleared for child audit'}
    write(output/'provenance.json',provenance)
    if args.auditor_sha256!=AUDITOR_SHA or sha(args.auditor)!=args.auditor_sha256:
        write(output/'failure.json',{'phase':'source pin','error':'pinned V19 auditor hash differs','GPU_successor':False});return 2
    observation=wait(args.parent_receipt,timeout=args.wait_seconds,interval=args.poll_interval)
    write(output/'parent_receipt_wait.json',observation)
    if not observation['terminal']:
        write(output/'failure.json',{'phase':'receipt wait','error':'terminal parent receipt not observed within bounded wait','worker_artifacts_read':False,'GPU_successor':False});return 3
    # Failed/timed-out terminal GPU parents are forwarded unchanged so V19 can
    # retain and report numerical-only or no-trace partial artifacts.
    need_label=args.parent_label
    if observation['receipt'].get('label')!=need_label:
        write(output/'failure.json',{'phase':'receipt identity','error':'terminal receipt label differs','worker_artifacts_read':False,'GPU_successor':False});return 4
    if not 0<args.audit_seconds<=120:raise ValueError('bounded CPU audit timeout required')
    start=time.monotonic()
    try:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        result=execute(command,capture_output=True,text=True,timeout=args.audit_seconds,env=env)
        (output/'audit.stdout.txt').write_text(result.stdout);(output/'audit.stderr.txt').write_text(result.stderr)
        write(output/'completion.json',{'CPU_audit_returncode':result.returncode,'parent_exit_code':observation['receipt']['exit_code'],'audit_elapsed_seconds':time.monotonic()-start,'closed_audit_present':(output/'closed_audit.json').is_file(),'GPU_successor':False,'quality_or_performance_promotion':False})
        if not (output/'closed_audit.json').is_file():
            write(output/'failure.json',{'phase':'CPU audit','error':'auditor did not retain its result receipt','GPU_successor':False})
            return result.returncode or 6
        return result.returncode
    except subprocess.TimeoutExpired as error:
        def text(value):return value.decode(errors='replace') if isinstance(value,bytes) else value or ''
        (output/'audit.stdout.txt').write_text(text(error.stdout));(output/'audit.stderr.txt').write_text(text(error.stderr))
        write(output/'failure.json',{'phase':'CPU audit','error':'bounded audit timeout','partial_audit_present':(output/'closed_audit.json').is_file(),'GPU_successor':False});return 5


def main():
    p=argparse.ArgumentParser();p.add_argument('--parent-receipt',type=Path,required=True);p.add_argument('--parent-label',required=True);p.add_argument('--input-dir',type=Path,required=True);p.add_argument('--spec',type=Path,required=True);p.add_argument('--spec-sha256',required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--auditor',type=Path,default=AUDITOR);p.add_argument('--auditor-sha256',default=AUDITOR_SHA);p.add_argument('--wait-seconds',type=float,default=720);p.add_argument('--poll-interval',type=float,default=1.);p.add_argument('--audit-seconds',type=float,default=120);args=p.parse_args()
    if not 0<args.wait_seconds<=720 or not .05<=args.poll_interval<=1 or not 0<args.audit_seconds<=120:p.error('limits: wait<=720s, poll0.05–1s, audit<=120s')
    return run(args)
if __name__=='__main__':raise SystemExit(main())
