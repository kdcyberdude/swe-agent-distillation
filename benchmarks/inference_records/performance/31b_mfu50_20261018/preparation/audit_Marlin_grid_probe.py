"""Independent first-attempt explicit-grid audit; retain failed numerical screens."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import runpy
import sqlite3
import statistics
import subprocess

from prepare_partition import ROOT,HERE,sha,save

MODES=('standalone','pending','communication_complete','reserved_pending')


def evaluate(work,spec):
    import torch
    from safetensors.torch import load_file
    folder=work/'results';rows=[json.loads(l) for l in (folder/'cases.jsonl').read_text().splitlines()] if (folder/'cases.jsonl').exists() else []
    expected=[(m,r,mode) for m in (1,1024) for r in range(3) for mode in MODES[r:]+MODES[:r]]
    abi={};comparisons=[]
    for m in (1,1024):
        path=folder/f'host_abi_M{m}.safetensors'
        if path.exists():
            samples=load_file(path,device='cpu')
            assert samples['native'].shape==samples['full_grid_shim'].shape==(m,5376)
            assert samples['native'].dtype==samples['full_grid_shim'].dtype==torch.bfloat16
            abi[m]=dict(identical=bool(torch.equal(samples['native'],samples['full_grid_shim'])),control=samples['native'])
    for i,row in enumerate(rows):
        assert (row['case'],row['batch'],row['repeat'],row['mode'])==(i,*expected[i])
        actual=load_file(folder/f'case{i:02d}.safetensors',device='cpu')['output'];control=abi[row['batch']]['control']
        assert actual.shape==control.shape and actual.dtype==control.dtype==torch.bfloat16
        assert hashlib.sha256(actual.view(torch.uint8).numpy().tobytes()).hexdigest()==row['native_output_sha256']
        same=bool(torch.equal(actual,control));assert same==row['native_output_identical']
        peer=row['producer'];assert peer['case']==i and peer['mode']==row['mode']
        delay=(peer['producer_release_ns']-peer['delay_start_ns'])/1e9
        if row['mode']!='standalone':assert .099<=delay<=.5 and row['enqueue']['before_ns']<row['enqueue']['after_ns']
        else:assert row['enqueue']=={}
        comparisons.append(dict(case=i,batch=row['batch'],mode=row['mode'],exact= same,finite=bool(torch.isfinite(actual).all()),
            mismatches=int((actual!=control).sum()),max_absolute_difference=float((actual.float()-control.float()).abs().max())))
    identities=[json.loads((folder/f'role{i}_identity.json').read_text()) for i in (0,1)]
    assert all(identity['UUID'].removeprefix('GPU-')==spec['operation_gpu_uuids'][i].removeprefix('GPU-')
        and identity['SMs']==170 and identity['capability']==[12,0] for i,identity in enumerate(identities))
    trace=[];db=work/'causal.sqlite';report=work/'causal.nsys-rep'
    assert db.is_file() and report.is_file() and db.stat().st_size+report.stat().st_size<=512*1024**2
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as c:
        assert c.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        strings=dict(c.execute('SELECT id,value FROM StringIds'))
        gpu,sms,capacity=next((g,s,cap) for g,uuid,s,cap in c.execute('SELECT id,uuid,smCount,maxShmemPerSm FROM TARGET_INFO_GPU')
            if uuid.removeprefix('GPU-')==spec['operation_gpu_uuids'][0].removeprefix('GPU-'))
        assert sms==170 and capacity==102400
        ranges={}
        for a,b,tid,text,si in c.execute('SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS'):
            name=text or strings.get(si,'')
            if name.startswith('gemma31b_causal_case'):
                assert name not in ranges;ranges[name]=(a,b,tid)
        assert len(ranges)==len(rows)
        api=defaultdict(list)
        for a,b,tid,corr in c.execute('SELECT start,end,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME'):
            api[tid//2**24,corr].append((a,b,tid))
        kernels=c.execute('SELECT start,end,globalPid,correlationId,demangledName,gridX,blockX,registersPerThread,staticSharedMemory,dynamicSharedMemory FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?',(gpu,)).fetchall()
    signatures={}
    for row in rows:
        a,b,tid=ranges[row['nvtx']];marlin=[];broadcast=[]
        for x,y,pid,corr,name,gx,bx,regs,static,dynamic in kernels:
            name=strings[name]
            if name.startswith('void marlin::Marlin<'):
                joins=[r for r in api.get((pid//2**24,corr),[]) if r[2]==tid and a<=r[0] and r[1]<=b]
                if len(joins)==1:marlin.append((x,y,gx,name,bx,regs,static,dynamic))
            if 'ncclDevKernel_Broadcast_RING_LL' in name and a<=x and y<=b:broadcast.append((x,y,gx,static+dynamic))
        grid=166 if row['mode']=='reserved_pending' and row['batch']==1024 else 170
        assert len(marlin)==1 and marlin[0][2]==grid and sum(marlin[0][-2:])==101376
        signature=marlin[0][3:];signatures.setdefault(row['batch'],signature);assert signature==signatures[row['batch']]
        if row['mode']=='standalone':assert not broadcast
        else:assert len(broadcast)==1 and broadcast[0][2:]==(1,98560)
        x,y,*_=marlin[0];overlap=sum(max(0,min(y,z)-max(x,w)) for w,z,_,_ in broadcast)
        if row['mode']=='communication_complete':assert overlap==0 and broadcast[0][1]<=x
        trace.append(dict(case=row['case'],batch=row['batch'],mode=row['mode'],grid=grid,
            Marlin_ms=(y-x)/1e6,broadcast_overlap_fraction=overlap/(y-x)))
    complete=len(rows)==24
    medians={str(m):{mode:statistics.median(values) for mode in MODES if
        (values:=[r['GPU_ms'] for r in rows if r['batch']==m and r['mode']==mode])} for m in (1,1024)}
    gates=dict(all24_outputs_identical=complete and all(r['exact'] and r['finite'] for r in comparisons),
        both_full_grid_ABI_checks_passed=len(abi)==2 and all(v['identical'] for v in abi.values()),
        every_pending_90pct_overlap=complete and all(r['broadcast_overlap_fraction']>=.9 for r in trace if r['mode'] in ('pending','reserved_pending')),
        M1024_reserved_10pct_faster=complete and medians['1024']['reserved_pending']<=.9*medians['1024']['pending'],
        M1024_reserved_within125pct_completed=complete and medians['1024']['reserved_pending']<=1.25*medians['1024']['communication_complete'],
        M1_reserved_within120pct_native=complete and medians['1']['reserved_pending']<=1.2*medians['1']['pending'])
    return dict(completed_cases=len(rows),full_grid_ABI_checks={str(k):v['identical'] for k,v in abi.items()},
        exact_output_comparisons=comparisons,median_projection_GPU_ms=medians,trace_cases=trace,prospective_gates=gates,
        local_grid_optimization_qualified=all(gates.values()),actual_device_identities=identities)


def audit():
    source=Path(__file__).resolve();archive=HERE/'audit_sources'/(sha(source)+'.py')
    if archive.exists():assert archive.read_bytes()==source.read_bytes()
    else:archive.write_bytes(source.read_bytes())
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-Marlin-grid-probe-20261018-v1'
    if not (job/'receipt.json').exists():print(json.dumps(dict(closed=False,pending=True)));return
    receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
    path=HERE/'Marlin_grid_probe_spec_v1.json';assert manifest['source_sha256'][str(path)]==sha(path)
    spec=json.loads(path.read_text());work=Path(spec['work'])
    code='''import hashlib,json,traceback
from pathlib import Path
from audit_Marlin_grid_probe import evaluate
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
        '--mount','type=bind,src='+str(ROOT)+',dst='+str(ROOT)+',readonly',
        '--mount','type=bind,src='+str(work)+',dst='+str(work)+',readonly',
        '--entrypoint','/usr/bin/python3',spec.get('image','sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'),'-B','-c',code]
    result=subprocess.run(command,capture_output=True,text=True,timeout=60)
    save(HERE/'Marlin_grid_probe_readonly_CPU_evaluation_v1.json',dict(returncode=result.returncode,command=command,
        stdout=result.stdout,stderr=result.stderr,CPU_only=True,original_artifacts_unchanged=True,auditor_sha256=sha(source)))
    assert result.returncode==0,result.stderr;detail=json.loads(result.stdout.strip().splitlines()[-1])
    closed=dict(closed=True,receipt=receipt,**detail,model_quality_qualified=False,useful_32K_MFU_qualified=False,
        whole_model_speedup_qualified=False,promoted=False,auditor_sha256=sha(source),
        scope='First-attempt repeated-row local grid calibration only. Original100ms-stall failure retained. No serving promotion.')
    closed['local_grid_optimization_qualified']=closed.get('local_grid_optimization_qualified',False) and receipt['exit_code']==0 and not receipt['timed_out']
    if receipt['exit_code']!=0:
        closed['failure_log_tail']=(job/'worker/operation.log').read_text()[-5000:]
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job,HERE.parent/'Marlin_grid_probe_v1/queue');retain(work,HERE.parent/'Marlin_grid_probe_v1/run')
    save(HERE/'Marlin_grid_probe_closed_audit_v1.json',closed)
    print(json.dumps({k:closed.get(k) for k in ('closed','completed_cases','full_grid_ABI_checks','local_grid_optimization_qualified','median_projection_GPU_ms','evaluation_error')}))


if __name__=='__main__':audit()
