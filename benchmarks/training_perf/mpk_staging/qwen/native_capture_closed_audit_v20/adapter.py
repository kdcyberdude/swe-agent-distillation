"""Bounded CPU successor preparation only; no queue submission or GPU successor."""
import argparse,json,subprocess,sys,time
from pathlib import Path

def run(receipt,spec,spec_sha,output,poll_seconds=720):
 if not 0<=poll_seconds<=720:raise ValueError('CPU poll bound exceeded')
 started=time.monotonic()
 while True:
  if Path(receipt).exists():
   row=json.loads(Path(receipt).read_text())
   if row.get('finished_utc') and type(row.get('exit_code'))is int:break
  if time.monotonic()-started>=poll_seconds:return {'passed':False,'parent_terminal':False,'worker_artifacts_read':False,'error':'Exact parent not terminal within bounded CPU poll'}
  time.sleep(min(2,max(.01,poll_seconds-(time.monotonic()-started))))
 command=[sys.executable,str(Path(__file__).with_name('audit.py')),'--spec',str(spec),'--spec-sha256',spec_sha,'--receipt',str(receipt),'--output',str(output)]
 reply=subprocess.run(command,timeout=120,check=False)
 return {'parent_terminal':True,'audit_exit_code':reply.returncode,'passed':reply.returncode==0,'GPU_successors':0}
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--receipt',required=True);parser.add_argument('--spec',required=True);parser.add_argument('--spec-sha256',required=True);parser.add_argument('--output',required=True);parser.add_argument('--poll-seconds',type=int,default=720);args=parser.parse_args();result=run(args.receipt,args.spec,args.spec_sha256,args.output,args.poll_seconds);print(json.dumps(result));raise SystemExit(0 if result['passed'] else 1)
