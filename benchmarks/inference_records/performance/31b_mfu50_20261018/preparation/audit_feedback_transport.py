"""Independent full-grid transport calibration audit, including original bytes."""
from collections import defaultdict
import json
from pathlib import Path
import runpy
import sqlite3
import statistics
import subprocess

from prepare_partition import ROOT,HERE,sha,save

MODES=('standalone','pending','communication_complete','cpu_pending')


def overlap_fraction(start,end,intervals):
    clipped=sorted((max(start,a),min(end,b)) for a,b in intervals if max(start,a)<min(end,b))
    merged=[]
    for a,b in clipped:
        if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(merged[-1][1],b))
        else:merged.append((a,b))
    return sum(b-a for a,b in merged)/(end-start)


def evaluate(work,spec):
    import torch
    from safetensors.torch import load_file
    folder=work/'results';rows=[json.loads(l) for l in (folder/'cases.jsonl').read_text().splitlines()]
    expected=[(m,r,mode) for m in (1,1024) for r in range(3) for mode in MODES[r:]+MODES[:r]]
    exact=[]
    for i,row in enumerate(rows):
        m,repeat,mode=expected[i];assert (row['case'],row['batch'],row['repeat'],row['mode'])==(i,m,repeat,mode)
        control=load_file(folder/f'M{m}.control.safetensors',device='cpu')['output']
        actual=load_file(folder/f'case{i:02d}.safetensors',device='cpu')['output']
        assert control.shape==actual.shape==(m,5376) and control.dtype==actual.dtype==torch.bfloat16
        same=bool(torch.equal(control,actual));assert same==row['native_output_identical']
        exact.append(same and bool(torch.isfinite(actual).all()))
        peer=row['producer'];assert peer['case']==i and peer['mode']==mode
        assert peer['delay_start_ns']<=peer['producer_release_ns']<=peer['completed_ns']
        if mode!='standalone':
            assert .099<=(peer['producer_release_ns']-peer['delay_start_ns'])/1e9<=.5
            assert row['received_GPU_payload']==[[[i+100]]*6,[[i+200]*6,[i+300]*6]]
            assert row['enqueue']['before_ns']<row['enqueue']['after_ns']
        else:assert row['enqueue']=={}
        if mode=='cpu_pending':assert row['pending_CPU_work_at_compute_start']==[True,True]
        else:assert row['pending_CPU_work_at_compute_start'] is None
    identities=[json.loads((folder/f'role{i}_identity.json').read_text()) for i in (0,1)]
    assert all(r['rank']==i and r['UUID'].removeprefix('GPU-')==spec['operation_gpu_uuids'][i].removeprefix('GPU-')
        and r['SMs']==170 and r['capability']==[12,0] for i,r in enumerate(identities))
    db=work/'causal.sqlite';trace=work/'causal.nsys-rep'
    assert db.is_file() and trace.is_file() and db.stat().st_size+trace.stat().st_size<=512*1024**2
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as c:
        assert c.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        strings=dict(c.execute('SELECT id,value FROM StringIds'))
        gpu,sms,capacity=next((g,s,cap) for g,u,s,cap in c.execute('SELECT id,uuid,smCount,maxShmemPerSm FROM TARGET_INFO_GPU')
            if u.removeprefix('GPU-')==spec['operation_gpu_uuids'][0].removeprefix('GPU-'))
        assert sms==170 and capacity==102400
        ranges={}
        for a,b,tid,text,si in c.execute('SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS'):
            name=text or strings.get(si,'')
            if name.startswith('gemma31b_feedback_case'):
                assert name not in ranges;ranges[name]=(a,b,tid)
        assert len(ranges)==len(rows)
        api=defaultdict(list)
        for a,b,tid,corr in c.execute('SELECT start,end,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME'):
            api[tid//2**24,corr].append((a,b,tid))
        kernels=c.execute('SELECT start,end,globalPid,correlationId,demangledName,gridX,blockX,registersPerThread,staticSharedMemory,dynamicSharedMemory FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?',(gpu,)).fetchall()
    signatures={};trials=[]
    for row in rows:
        a,b,tid=ranges[row['nvtx']];marlin=[];broadcast=[]
        for x,y,pid,corr,name,gx,bx,regs,static,dynamic in kernels:
            name=strings[name]
            if name.startswith('void marlin::Marlin<'):
                joins=[r for r in api.get((pid//2**24,corr),[]) if r[2]==tid and a<=r[0] and r[1]<=b]
                if len(joins)==1:marlin.append((x,y,gx,name,bx,regs,static,dynamic))
            if 'ncclDevKernel_Broadcast_RING_LL' in name and a<=x and y<=b:broadcast.append((x,y,gx,static+dynamic))
        assert len(marlin)==1 and marlin[0][2]==170 and sum(marlin[0][-2:])==101376
        signature=marlin[0][3:];signatures.setdefault(row['batch'],signature);assert signature==signatures[row['batch']]
        assert len(broadcast)==(2 if row['mode'] in ('pending','communication_complete') else 0)
        assert all(k[2:]==(1,98560) for k in broadcast)
        x,y,*_=marlin[0];overlap=overlap_fraction(x,y,[(w,z) for w,z,*_ in broadcast])
        if row['mode']=='communication_complete':assert overlap==0 and max(k[1] for k in broadcast)<=x
        trials.append(dict(case=row['case'],batch=row['batch'],mode=row['mode'],Marlin_ms=(y-x)/1e6,
            actual_NCCL_broadcast_kernels=len(broadcast),NCCL_overlap_fraction=overlap))
    complete=len(rows)==24 and json.loads((folder/'receiver.json').read_text())['completed'] and json.loads((folder/'producer.json').read_text())['completed']
    medians={str(m):{mode:statistics.median(values) for mode in MODES if (values:=[r['GPU_ms'] for r in rows if r['batch']==m and r['mode']==mode])} for m in (1,1024)}
    gates=dict(all24_native_outputs_exact=complete and all(exact),CPU_work_actually_pending=complete,
        native_M1024_pending_90pct_overlap=complete and all(r['NCCL_overlap_fraction']>=.9 for r in trials if r['batch']==1024 and r['mode']=='pending'),
        CPU_M1024_10pct_faster_than_pending=complete and medians['1024']['cpu_pending']<=.9*medians['1024']['pending'],
        CPU_M1024_within125pct_completed=complete and medians['1024']['cpu_pending']<=1.25*medians['1024']['communication_complete'],
        CPU_M1_within125pct_completed=complete and medians['1']['cpu_pending']<=1.25*medians['1']['communication_complete'])
    return dict(completed_cases=len(rows),median_projection_GPU_ms=medians,prospective_gates=gates,
        local_transport_qualified=all(gates.values()),actual_trace_cases=trials,actual_device_identities=identities)


def audit():
    source=Path(__file__).resolve();archive=HERE/'audit_sources'/(sha(source)+'.py')
    if archive.exists():assert archive.read_bytes()==source.read_bytes()
    else:archive.write_bytes(source.read_bytes())
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-feedback-transport-20261018-v1'
    if not (job/'receipt.json').exists():print(json.dumps(dict(closed=False,pending=True)));return
    receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
    path=HERE/'feedback_transport_spec_v1.json';assert manifest['source_sha256'][str(path)]==sha(path);spec=json.loads(path.read_text());work=Path(spec['work'])
    code='''import hashlib,json,traceback
from pathlib import Path
from audit_feedback_transport import evaluate
work=Path(%r);spec=json.loads(Path(%r).read_text())
try:payload=evaluate(work,spec)
except Exception:payload=dict(evaluation_error=traceback.format_exc())
payload['artifact_sha256']={}
for p in sorted(work.glob('results/*'))+sorted(work.glob('causal.*')):
 if p.is_file():
  with p.open('rb') as f:payload['artifact_sha256'][str(p)]=hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps(payload))
'''%(str(work),str(path))
    command=['docker','run','--rm','--network','none','--read-only','--cpus','1','--memory','2g','--tmpfs','/tmp:rw,size=128m',
        '-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=','-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',
        '-e','PYTHONPATH='+str(HERE)+':'+str(ROOT/'benchmarks/training_perf'),
        '--mount','type=bind,src='+str(ROOT)+',dst='+str(ROOT)+',readonly','--mount','type=bind,src='+str(work)+',dst='+str(work)+',readonly',
        '--entrypoint','/usr/bin/python3','sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399','-B','-c',code]
    result=subprocess.run(command,capture_output=True,text=True,timeout=60)
    save(HERE/'feedback_transport_readonly_CPU_evaluation_v1.json',dict(returncode=result.returncode,command=command,
        stdout=result.stdout,stderr=result.stderr,auditor_sha256=sha(source),CPU_only=True,original_artifacts_unchanged=True))
    assert result.returncode==0,result.stderr;detail=json.loads(result.stdout.strip().splitlines()[-1])
    report=dict(closed=True,receipt=receipt,**detail,model_quality_qualified=False,useful_32K_MFU_qualified=False,
        whole_model_speedup_qualified=False,promoted=False,auditor_sha256=sha(source),scope='Local repeated-row two-message feedback calibration; no PPUtils implementation or native SWE result.')
    report['local_transport_qualified']=report.get('local_transport_qualified',False) and receipt['exit_code']==0 and not receipt['timed_out']
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job,HERE.parent/'feedback_transport_v1/queue');retain(work,HERE.parent/'feedback_transport_v1/run')
    save(HERE/'feedback_transport_closed_audit_v1.json',report)
    print(json.dumps({k:report.get(k) for k in ('closed','completed_cases','local_transport_qualified','median_projection_GPU_ms','evaluation_error')}))


if __name__=='__main__':audit()
