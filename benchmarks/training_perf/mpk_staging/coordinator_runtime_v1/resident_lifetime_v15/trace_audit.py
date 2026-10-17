"""Closed external Nsight SQLite + actual64-bit END trace audit, CPU-only."""
import argparse,hashlib,json,re,sqlite3
from pathlib import Path

def audit(receipt_path,sqlite_path,result_path,host_path):
    receipt=json.loads(Path(receipt_path).read_text())
    if not receipt.get('finished_utc') or type(receipt.get('exit_code')) is not int:
        raise ValueError('GPU parent not terminal; no worker/trace reads permitted')
    if receipt['exit_code']!=0 or receipt.get('timed_out',False):
        raise ValueError('failed/timed-out GPU parent cannot pass resident milestone')
    result=json.loads(Path(result_path).read_text());host=json.loads(Path(host_path).read_text())
    root=Path(result_path).parent;completion=json.loads((root/'completion.json').read_text())
    if (root/'failure.json').exists() or not completion.get('completed') or completion.get('tokens_exact')!=335:raise ValueError('partial/failed resident result cannot pass trace milestone')
    if result['host_model_launches']!=1 or host['host_launches']!=1 or len(result['token_ids'])!=335 or result['completed_model_steps']!=334:raise ValueError('complete original335 one-launch run required')
    trace=result['device_END_trace']
    if len(trace)!=335 or any(b[0]<a[0] for a,b in zip(trace,trace[1:])) or [r[1] for r in trace]!=list(range(335)):raise ValueError('actual bounded64-bit END trace incomplete')
    prompt=trace[0][2]
    if not 1<=prompt<32768 or any(row[2:]!=[prompt+i,result['token_ids'][i]] for i,row in enumerate(trace)):raise ValueError('END position/token progression differs')
    duration=trace[-1][0]-trace[0][0]
    if duration<=0:raise ValueError('multiple device iterations lack elapsed time')
    db=sqlite3.connect(Path(sqlite_path).resolve().as_uri()+'?mode=ro',uri=True)
    try:
        columns={r[1] for r in db.execute('PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)')}
        required={'start','end','demangledName','deviceId','streamId','globalPid'}
        if not required<=columns:raise ValueError('unsupported actual Nsight kernel schema')
        rows=db.execute('SELECT k.start,k.end,k.deviceId,k.streamId,k.globalPid,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id').fetchall()
    finally:db.close()
    worker=[r for r in rows if re.search(r'(?:^|\s)worker_kernel\(',r[5])]
    scheduler=[r for r in rows if re.search(r'(?:^|\s)scheduler_kernel\(',r[5])]
    if len(worker)!=1 or len(scheduler)!=1:raise ValueError('must trace exactly one worker and one scheduler CUDA launch')
    w=worker[0];s=scheduler[0]
    if (w[2],w[4])!=(s[2],s[4]) or w[3]==s[3]:raise ValueError('split worker/scheduler process/device/streams differ')
    overlap=min(w[1],s[1])-max(w[0],s[0])
    if overlap<duration:raise ValueError('kernel lifetime overlap does not span actual device iterations')
    return {'passed':True,'worker_launches':1,'scheduler_launches':1,'device_END_rows':335,'completed_model_steps':334,'device_END_duration_ns':duration,'kernel_overlap_ns':overlap,'worker_duration_ns':w[1]-w[0],'scheduler_duration_ns':s[1]-s[0],'input_sha256':{str(Path(p)):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (receipt_path,sqlite_path,result_path,host_path)},'scope':'native prefill plus resident B1 greedy model decoding; no full serving/quality/600s claim'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--receipt',required=True);p.add_argument('--sqlite',required=True);p.add_argument('--result',required=True);p.add_argument('--host',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    try:r=audit(a.receipt,a.sqlite,a.result,a.host)
    except Exception as e:r={'passed':False,'error_type':type(e).__name__,'error':str(e)}
    out=Path(a.output)
    if out.exists():raise ValueError('never overwrite closed audit')
    out.write_text(json.dumps(r,indent=2)+'\n');raise SystemExit(0 if r['passed'] else 1)
