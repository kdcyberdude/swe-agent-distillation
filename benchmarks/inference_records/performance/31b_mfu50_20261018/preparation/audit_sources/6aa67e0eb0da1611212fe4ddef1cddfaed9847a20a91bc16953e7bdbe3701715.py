"""Independently audit the original prospective native-operation causal controls."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import runpy
import sqlite3
import statistics
import subprocess

from prepare_partition import ROOT,HERE,sha,save

MODES=('standalone','pending','communication_complete')


def evaluate(work,spec):
    import torch
    from safetensors.torch import load_file
    samples=load_file(work/'results/outputs.safetensors',device='cpu')
    cases=[json.loads(l) for l in (work/'results/cases.jsonl').read_text().splitlines()]
    receiver=json.loads((work/'results/receiver.json').read_text());producer=json.loads((work/'results/producer.json').read_text())
    assert receiver['completed'] and producer['completed'] and receiver['cases']==len(cases)==len(producer['cases'])==18
    expected=[(m,r,mode) for m in (1,1024) for r in range(3) for mode in MODES[r:]+MODES[:r]]
    for i,(row,(m,r,mode),peer) in enumerate(zip(cases,expected,producer['cases'],strict=True)):
        assert (row['case'],row['batch'],row['repeat'],row['mode'])==(i,m,r,mode) and row['producer']==peer
        assert row['native_output_identical'] and row['GPU_ms']>0 and row['wall_ms']>0
        control=samples[f'M{m}.control'];assert tuple(control.shape)==(m,5376) and str(control.dtype)=='torch.bfloat16'
        digest=hashlib.sha256(control.view(torch.uint8).numpy().tobytes()).hexdigest()
        assert row['native_output_sha256']==digest
        if r==0:assert torch.equal(control,samples[f'M{m}.{mode}'])
        assert peer['case']==i and peer['mode']==mode and peer['delay_start_ns']<=peer['producer_release_ns']<=peer['completed_ns']
        if mode!='standalone':
            assert .099<=(peer['producer_release_ns']-peer['delay_start_ns'])/1e9<=.5
            assert row['enqueue']['before_ns']<row['enqueue']['after_ns']
        else:assert row['enqueue']=={}
    identities=[json.loads((work/f'results/role{i}_identity.json').read_text()) for i in (0,1)]
    assert all(row['rank']==i and row['UUID'].removeprefix('GPU-')==spec['operation_gpu_uuids'][i].removeprefix('GPU-')
        and row['capability']==[12,0] and row['SMs']==170 for i,row in enumerate(identities))
    db=work/'causal.sqlite';report=work/'causal.nsys-rep';assert db.is_file() and report.is_file()
    assert db.stat().st_size+report.stat().st_size<=512*1024**2
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as c:
        assert c.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        strings=dict(c.execute('SELECT id,value FROM StringIds'))
        target=c.execute('SELECT id,uuid,smCount,maxShmemPerSm FROM TARGET_INFO_GPU').fetchall()
        gpu,uuid,sms,capacity=next(r for r in target if r[1].removeprefix('GPU-')==spec['operation_gpu_uuids'][0].removeprefix('GPU-'))
        assert sms==170 and capacity==102400
        ranges={}
        for a,b,tid,text,si in c.execute('SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS'):
            name=text or strings.get(si,'')
            if name.startswith('gemma31b_causal_case'):
                assert name not in ranges and b>a;ranges[name]=(a,b,tid)
        assert len(ranges)==18
        api=defaultdict(list)
        for a,b,tid,corr in c.execute('SELECT start,end,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME'):
            api[tid//2**24,corr].append((a,b,tid))
        kernels=c.execute('SELECT start,end,globalPid,correlationId,demangledName,gridX,blockX,staticSharedMemory,dynamicSharedMemory FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?',(gpu,)).fetchall()
    trace_checks=[]
    for row in cases:
        a,b,tid=ranges[row['nvtx']];marlin=[];broadcast=[]
        for x,y,pid,corr,name,gx,bx,static,dynamic in kernels:
            name=strings[name]
            if name.startswith('void marlin::Marlin<'):
                joins=[r for r in api.get((pid//2**24,corr),[]) if r[2]==tid and a<=r[0] and r[1]<=b]
                if len(joins)==1:marlin.append((x,y,gx,static+dynamic))
            if 'ncclDevKernel_Broadcast_RING_LL' in name and a<=x and y<=b:
                broadcast.append((x,y,gx,static+dynamic))
        assert len(marlin)==1 and marlin[0][2:]==(170,101376),'Native projection launch differs from the model trace'
        if row['mode']=='standalone':assert not broadcast
        else:assert len(broadcast)==1 and broadcast[0][2:]==(1,98560),'Broadcast launch differs from the model trace'
        x,y,_,_=marlin[0];overlap=sum(max(0,min(y,z)-max(x,w)) for w,z,_,_ in broadcast)/1e6
        if row['mode']=='communication_complete':assert overlap==0 and broadcast[0][1]<=x
        trace_checks.append(dict(case=row['case'],batch=row['batch'],mode=row['mode'],Marlin_ms=(y-x)/1e6,
            broadcast_Marlin_overlap_ms=overlap,declared_pending_overlap_gate_passed=overlap>=50 if row['mode']=='pending' else None))
    medians={str(m):{mode:statistics.median(r['GPU_ms'] for r in cases if r['batch']==m and r['mode']==mode) for mode in MODES} for m in (1,1024)}
    gates={m:dict(pending_over50ms=v['pending']>50,pending_over2x_larger_control=v['pending']>2*max(v['standalone'],v['communication_complete']),
        every_pending_trace_overlap_over50ms=all(r['declared_pending_overlap_gate_passed'] for r in trace_checks if str(r['batch'])==m and r['mode']=='pending')) for m,v in medians.items()}
    return dict(all_native_outputs_identical=True,actual_broadcast_source_gate_completed=True,actual_100ms_producer_wait_verified=True,
        case_coverage_verified=True,median_projection_GPU_ms=medians,prospective_gates=gates,actual_trace_cases=trace_checks,
        actual_device_identities=identities,receiver=receiver,
        local_causal_delay_qualified=all(all(v.values()) for v in gates.values()),
        trace_files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in (db,report)])


def evaluate_readonly(work,path):
    # safetensors writes mode0600 in the owned root-run container. Read original
    # bytes in a CPU-only read-only container; do not chmod or replace evidence.
    code='''import hashlib,json,traceback
from pathlib import Path
from audit_NCCL_Marlin_causal import evaluate
work=Path(%r);spec=json.loads(Path(%r).read_text())
try:payload=evaluate(work,spec)
except Exception:payload=dict(evaluation_error=traceback.format_exc())
payload['artifact_sha256']={}
for p in sorted((work/'results').glob('*')):
 if p.is_file():
  with p.open('rb') as f:payload['artifact_sha256'][str(p)]=hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps(payload))
'''%(str(work),str(path))
    image='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
    command=['docker','run','--rm','--network','none','--read-only','--cpus','1','--memory','2g','--tmpfs','/tmp:rw,size=128m',
        '-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=','-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',
        '-e','PYTHONPATH='+str(HERE)+':'+str(ROOT/'benchmarks/training_perf'),
        '--mount','type=bind,src='+str(ROOT)+',dst='+str(ROOT)+',readonly',
        '--mount','type=bind,src='+str(work)+',dst='+str(work)+',readonly',
        '--entrypoint','/usr/bin/python3',image,'-B','-c',code]
    result=subprocess.run(command,capture_output=True,text=True,timeout=60)
    receipt=dict(returncode=result.returncode,command=command,stdout=result.stdout,stderr=result.stderr,CPU_only=True,
        original_artifacts_unchanged=True,auditor_sha256=sha(Path(__file__).resolve()))
    save(HERE/'NCCL_Marlin_causal_readonly_CPU_evaluation_v1.json',receipt)
    assert result.returncode==0,result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def audit():
    source=Path(__file__).resolve();archive=HERE/'audit_sources'/(sha(source)+'.py');archive.parent.mkdir(exist_ok=True)
    if archive.exists():assert archive.read_bytes()==source.read_bytes()
    else:archive.write_bytes(source.read_bytes())
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-NCCL-Marlin-causal-20261018-v1'
    if not (job/'receipt.json').exists():print(json.dumps(dict(closed=False,pending=True)));return
    receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
    path=HERE/'NCCL_Marlin_causal_spec_v1.json';assert sha(path)==manifest['source_sha256'][str(path)];spec=json.loads(path.read_text());work=Path(spec['work'])
    result=dict(closed=True,receipt=receipt,local_causal_delay_qualified=False,model_quality_qualified=False,
        useful_32K_MFU_qualified=False,whole_model_speedup_qualified=False,promoted=False,
        scope='Unchanged original native31B projection with repeated calibration rows and two-rank broadcast plumbing. '
              'The original50ms/2x/actual-overlap gates remain. A positive control proves this local stall mechanism, '
              'not its complete share of native agent/SWE runtime, a scheduler fix, quality or sustainedMFU.')
    try:
        detail=evaluate_readonly(work,path);result.update(detail)
        if 'evaluation_error' in detail:result['audit_failure']=detail['evaluation_error']
        result['local_causal_delay_qualified'] &= receipt['exit_code']==0 and not receipt['timed_out']
    except Exception as error:result['audit_failure']=type(error).__name__+': '+str(error)
    result['source_sha256']={str(p):sha(p) for p in (source,path,job/'job.json',job/'receipt.json')}
    result['source_sha256'].update(result.get('artifact_sha256',{}))
    if receipt['exit_code']!=0:result['failure_log_tail']='\n'.join((job/'worker/operation.log').read_text().splitlines()[-35:]) if (job/'worker/operation.log').exists() else (job/'log.txt').read_text()[-4000:]
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job,HERE.parent/'NCCL_Marlin_causal_v1/queue')
    if work.exists():retain(work,HERE.parent/'NCCL_Marlin_causal_v1/run')
    save(HERE/'NCCL_Marlin_causal_closed_audit_v1.json',result)
    print(json.dumps({k:result.get(k) for k in ('closed','local_causal_delay_qualified','median_projection_GPU_ms','audit_failure')}))


if __name__=='__main__':audit()
