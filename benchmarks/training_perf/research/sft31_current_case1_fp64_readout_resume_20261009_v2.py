"""Independent CPU receipt/reference/FP32-to-BF16 and RoPE route audit."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

from sft31_current_case1_metadata_audit_resume_20261009_v2 import HERE, ROOT, JOB as CAPTURE, POLICY, array, audit, entries, read, require, sha, values, write

JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_case1_FP64_gQ_resume_20261009_gpu0_v2'
AP=HERE/'sft31-current-case1-FP64-gQ-resume-20261009-admitted-plan-v2.json'
MF=HERE/'sft31-current-case1-FP64-gQ-resume-20261009-manifest-admitted-v2.json'
UUID='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'


def bf16_bits(x):
    import numpy as np
    bits=np.asarray(x,dtype=np.float32).view(np.uint32)
    return ((bits+np.uint32(32767)+((bits>>16)&1))>>16).astype(np.uint16)


def independent_metrics(actual,reference,head):
    import numpy as np
    require(actual.shape==reference.shape==(1024,512) and np.isfinite(actual).all() and np.isfinite(reference).all(),'Finite full retained head')
    difference=actual-reference;absolute=np.abs(difference);rms=float(np.sqrt(np.mean(np.square(reference))))
    # Same predeclared BF16 grid, independently evaluated in this reader.
    step=np.exp2(np.maximum(np.frexp(np.abs(reference))[1]-8,-133))
    rounded=np.copysign(np.rint(np.abs(reference)/step)*step,reference)
    step=np.exp2(np.maximum(np.frexp(np.abs(rounded))[1]-8,-133))
    allowance=1.5*step+1e-6*rms
    bad=absolute>allowance
    row_rms=np.sqrt(np.mean(reference*reference,axis=1));row_error=np.sqrt(np.mean(difference*difference,axis=1))
    row_bad=row_error>.0045*row_rms
    ratio=np.divide(row_error,row_rms,out=np.zeros_like(row_error),where=row_rms!=0)
    points=[]
    for row,dim in np.argwhere(bad):
        points.append({'head':head,'absolute_query_position':1024+int(row),'feature':int(dim),
                       'reference64':float(reference[row,dim]),'actual_FP32':float(actual[row,dim]),
                       'absolute_error':float(absolute[row,dim]),'coordinate_budget':float(allowance[row,dim]),
                       'error_over_budget':float(absolute[row,dim]/allowance[row,dim])})
    return {'assessed_elements':int(actual.size),'reference_RMS':rms,
            'coordinate_budget_pass':not bool(bad.any()),'row_budget_pass':not bool(row_bad.any()),
            'coordinate_violations':int(bad.sum()),'row_violations':int(row_bad.sum()),
            'relative_L2':float(np.sqrt(np.sum(difference*difference)/np.sum(reference*reference))) if rms else None,
            'absolute_error_quantiles':dict(zip(('p50','p95','p99','max'),np.quantile(absolute,(.5,.95,.99,1)).tolist())),
            'max_row_RMSE_over_reference_RMS':float(ratio.max()),'zero_reference_rows':int((row_rms==0).sum()),
            'nonzero_error_on_zero_reference_rows':int(((row_rms==0)&(row_error>0)).sum()),
            'significant_error_count':int((absolute>1e-6*rms).sum()),'all_coordinate_violations':points}


def assert_metrics(actual,reported):
    for key,value in actual.items():
        if key=='all_coordinate_violations':continue
        other=reported[key]
        if isinstance(value,dict):
            require(all(math.isclose(v,other[k],rel_tol=1e-12,abs_tol=1e-30) for k,v in value.items()),'Independent descriptive quantiles: '+key)
        elif isinstance(value,float):
            require(math.isclose(value,other,rel_tol=1e-12,abs_tol=1e-30),'Independent descriptive metric: '+key)
        else:require(value==other,'Independent strict metric/count: '+key)


def actual_binding():
    launch,receipt,manifest,plan=read(JOB/'launch.json'),read(JOB/'receipt.json'),read(MF),read(AP)
    require(read(JOB/'job.json')==manifest and sha(JOB/'job.json')==launch['job_sha256'],'Actual immutable manifest binding')
    require(manifest['source_sha256']==launch['source_sha256']=={**plan['source_sha256'],str(AP):sha(AP)},'Exact actual source closure')
    for name,digest in manifest['source_sha256'].items():
        require(sha(name)==sha(JOB/'sources'/digest)==digest,'Executed frozen source/evidence archive: '+name)
    expanded=[x.replace('{output}',str(JOB/'worker')) for x in manifest['command']]
    require(launch['command']==receipt['command']==expanded and manifest['label']==receipt['label']==JOB.name,'Actual executed argv/label')
    require(manifest['gpus']==launch['gpus']==receipt['gpus']==[0] and launch['uuids']==[UUID] and len(launch['cores'])==1
            and manifest['kind']=='diagnostic' and manifest['diagnostic_timing'] is True
            and manifest['cpu_threads']==manifest['worker_threads']==1 and manifest['max_ram_gib']==16
            and manifest['max_gpu_memory_mib']=={'0':12288} and manifest['timeout_seconds']==210,'Actual bounded diagnostic allocation')
    require(receipt['exit_code']==0 and receipt['reason']=='completed' and receipt['timed_out'] is False
            and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=210,'Clean resource-bounded operation completion')
    require(launch['environment']['CUDA_VISIBLE_DEVICES']==UUID and launch['environment']['CUBLAS_WORKSPACE_CONFIG']==':4096:8','Actual owned GPU/workspace environment')
    runtime=read(JOB/'worker/result.json');proof=Path(runtime['reference_proof']['path'])
    require(read(JOB/'worker/executed-plan.json')==plan and runtime['plan_SHA256']==sha(AP) and runtime['policy']==POLICY
            and runtime['reference_proof']=={'path':str(proof),'sha256':sha(proof),'bytes':proof.stat().st_size}
            and proof==JOB/'worker/same-input-reference64.safetensors','Exact actual retained FP64 proof')
    require(runtime['capture_C1_preserved'] is True and runtime['same_represented_inputs_and_incoming'] is True
            and runtime['flags_restored'] is True and runtime['new_FP64_GEMMs']==20
            and runtime['new_SDPA_calls']==runtime['new_model_loads']==runtime['training_calls']==runtime['optimizer_calls']==0
            and runtime['original_full_gradient_gate'] is False and runtime['performance_qualified'] is False
            and runtime['promotion'] is False and runtime['training_quality']=='UNMEASURED','Actual scoped result')
    r=runtime['resources']
    require(r['CPU_affinity']==launch['cores'] and r['Torch_threads']==r['Torch_interop_threads']==1
            and 0<r['wall_seconds']<=180 and 0<r['peak_RSS_bytes']<=16*2**30
            and 0<r['max_allocator_reserved_bytes']<=10*2**30,'Actual worker resource counters')
    old=audit()
    require(old['status']=='ALL12_ACTUAL_CAPTURE_AND_ARCHIVE_BINDINGS_PASS'
            and old['selected_attention']==runtime['selected_attention'],'Common actual represented operands/incoming/capture preserved')
    require(set(entries(proof)[1])=={f'head{h}.{kind}_reference64' for h in (20,21,22,23) for kind in ('gQ','Y')},'Complete four-head proof inventory')
    return runtime,proof,receipt,old


def cast_and_rope():
    import numpy as np
    buffers={};reports={}
    for mode in ('control','candidate'):
        path=CAPTURE/'worker'/mode/'rank4.local.safetensors'
        raw=np.array(array(path,'attention.efficient.gQ_FP32.selected')[0],copy=True)
        cast=bf16_bits(raw)
        observed=np.asarray(array(path,'rotary.query.gY.selected')[0]).transpose(1,0,2)
        require(np.array_equal(cast,observed),'Actual FP32→BF16 Q gradient cast equals observed rotary incoming')
        g=values(array(path,'rotary.query.gY.selected'))
        cos=values(array(path,'rotary.cos.selected'))[:,:,None,:]
        sin=values(array(path,'rotary.sin.selected'))[:,:,None,:]
        product_cos=values(bf16_bits(g*cos));product_sin=values(bf16_bits(g*sin))
        # Transpose of rotate_half: [g_second, -g_first]. Each original
        # BF16 multiplication and final branch accumulation rounds separately.
        rotate_transpose=np.concatenate((product_sin[...,256:],-product_sin[...,:256]),axis=-1)
        staged=bf16_bits(product_cos+rotate_transpose)
        actual=np.asarray(array(path,'layer5.q_norm.gY.selected'))
        require(np.array_equal(staged,actual),'Original staged BF16 RoPE backward exactly reproduces saved qnorm incoming')
        buffers[mode]={'FP32':raw,'BF16':cast,'qnorm_gY':np.array(actual[0].transpose(1,0,2),copy=True)}
        reports[mode]={'full_FP32_to_BF16_cast_equals_saved_rotary_gY':True,'full_staged_RoPE_derivative_equals_saved_qnorm_gY':True,
                       'outlier_gQ_FP32':float(raw[3,769,104]),'outlier_BF16_bits':int(cast[3,769,104]),
                       'outlier_BF16_value':float(values(cast[3,769,104:105])[0])}
    a,b=buffers['control'],buffers['candidate'];by_head=[]
    for index,head in enumerate((20,21,22,23)):
        fp= a['FP32'][index].view(np.uint32)!=b['FP32'][index].view(np.uint32)
        bf= a['BF16'][index]!=b['BF16'][index]
        dx= a['qnorm_gY'][index]!=b['qnorm_gY'][index]
        by_head.append({'head':head,'FP32_bit_differences':int(fp.sum()),'BF16_cast_differences':int(bf.sum()),
                        'qnorm_incoming_BF16_differences':int(dx.sum()),'total_elements':int(fp.size)})
    points=[]
    for h,row,dim in np.argwhere(a['BF16']!=b['BF16']):
        points.append({'head':20+int(h),'absolute_query_position':1024+int(row),'feature':int(dim),
                       'native_FP32':float(a['FP32'][h,row,dim]),'candidate_FP32':float(b['FP32'][h,row,dim]),
                       'native_BF16_bits':int(a['BF16'][h,row,dim]),'candidate_BF16_bits':int(b['BF16'][h,row,dim])})
    return {'arms':reports,'by_head':by_head,'all116_cast_divergence_coordinates':points,
            'interpretation':'Selected downstream rotary and qnorm incoming differences are reproduced by the saved SDPA gradients through the unchanged casts and RoPE derivative. No independent selected RoPE derivative discrepancy observed. qnorm input VJP is not retained and remains unassessed.'}


def readout():
    import numpy as np
    runtime,proof,receipt,capture=actual_binding();heads=[]
    for index,head in enumerate((20,21,22,23)):
        reference=np.array(array(proof,f'head{head}.gQ_reference64'),copy=True)
        forward=array(proof,f'head{head}.Y_reference64')
        require(reference.dtype==np.float64 and np.isfinite(forward).all(),'Retained finite FP64 reference')
        source=runtime['head_reports'][index];require(source['query_head']==head,'Original assessed head order')
        arms={}
        for mode in ('control','candidate'):
            actual=np.array(array(CAPTURE/'worker'/mode/'rank4.local.safetensors','attention.efficient.gQ_FP32.selected')[0,index],dtype=np.float64)
            arms[mode]=independent_metrics(actual,reference,head);assert_metrics(arms[mode],source['metrics'][mode])
        heads.append({'head':head,'independent_metrics':arms})
    require(all(h['independent_metrics'][m]['coordinate_budget_pass']==(h['head']!=23)
                and h['independent_metrics'][m]['row_budget_pass'] and h['independent_metrics'][m]['coordinate_violations']==int(h['head']==23)
                for h in heads for m in ('control','candidate')),'Both strict head23 failures preserved independently')
    evidence={str(p):sha(p) for p in (AP,MF,JOB/'job.json',JOB/'launch.json',JOB/'receipt.json',JOB/'worker/result.json',proof,
              HERE/'sft31-current-case1-metadata-audit-resume-20261009-result-v2.json',Path(__file__).resolve())}
    return {'schema':'sft31_current_case1_FP64_independent_CPU_readout_v2',
            'status':'ACTUAL_REFERENCE_AND_BF16_ROUTE_AUDIT_PASS_STRICT_HEAD23_FAILURE_RETAINED',
            'actual_operation_job':str(JOB),'actual_capture_job':str(CAPTURE),'operation_finished_utc':receipt['finished_utc'],
            'actual_operation_receipt_exit_code':0,'actual_capture_receipt_exit_code':1,'selected_attention':capture['selected_attention'],
            'policy':POLICY,'policy_scope':'Each full1024×512 head. Metrics equivalence1e-12 relative is descriptive reduction roundoff only; all exact strict pass/fail and counts retained.',
            'head_reports':heads,'derivative_route':cast_and_rope(),'evidence_SHA256':evidence,
            'both_gQ_strict_accuracy_qualified':False,'original_full_gradient_gate':False,'training_quality':'UNMEASURED',
            'promotion':False,'performance_qualified':False,
            'next_retained_RoPE_derivative_check_needed':False,
            'next_dependency':'A selected RoPE derivative recheck adds no information after exact staged reconstruction. qnorm input VJP and other heads/tiles/full model remain unassessed; root should select a next diagnostic from the original unresolved full-gradient gate.',
            'scope':'Three selected heads pass. Both implementations fail one tiny head23 coordinate against the common retained FP64 reference; no row failures. This is not proof of owner corruption or an independent all-rank failure. No speed/quality claim.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print(json.dumps({'default_off':True,'GPU_calls':0,'new_GEMMs':0,'framework_imports':0}));return
    require(a.output and sorted(os.sched_getaffinity(0))==[46] and all(os.environ.get(v)=='1' for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')),'One CPU46/math thread')
    began=time.monotonic();started=datetime.now(timezone.utc).isoformat()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(RuntimeError('Independent CPU120s')));signal.alarm(120)
    report=readout();report.update(started_utc=started,finished_utc=datetime.now(timezone.utc).isoformat(),actual_argv=sys.argv)
    report['resources']={'CPU_affinity':sorted(os.sched_getaffinity(0)),'math_threads':1,'wall_seconds':time.monotonic()-began,
                         'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_calls':0,'new_GEMMs':0,
                         'framework_imports':int('torch' in sys.modules)}
    require(report['resources']['wall_seconds']<=120 and report['resources']['peak_RSS_bytes']<=2**30
            and report['resources']['framework_imports']==0,'Actual bounded CPU audit')
    write(a.output,report);require(a.output.stat().st_size<=16*2**20,'Retained16MiB readout');signal.alarm(0)
    print(json.dumps({'status':report['status'],'SHA256':sha(a.output),'resources':report['resources'],
                      'cast_counts':report['derivative_route']['by_head']}))


if __name__=='__main__':main()
