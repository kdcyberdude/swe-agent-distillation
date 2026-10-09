"""Independent CPU readout of the bounded GPU-layout operation screen."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def require(value,message):
    if not value:raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def close(a,b):
    require(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),'Retained timing/formula differs')


def tensors(path):
    with path.open('rb') as stream:
        size=int.from_bytes(stream.read(8),'little')
        require(0<size<16*1024**2,'Invalid safetensors header')
        header=json.loads(stream.read(size))
    return size+8,{k:v for k,v in header.items() if k!='__metadata__'}


def paired_arrays(left,right):
    import numpy as np
    lo,lh=tensors(left);ro,rh=tensors(right)
    require(lh==rh,'Paired retained array geometry/dtype differs')
    results=[]
    with left.open('rb') as a,right.open('rb') as b:
        for name,meta in lh.items():
            begin,end=meta['data_offsets'];size=end-begin
            width={'BF16':2,'I32':4}.get(meta['dtype'])
            require(width and size==math.prod(meta['shape'])*width,'Unexpected represented array contract')
            a.seek(lo+begin);b.seek(ro+begin);remaining=size
            while remaining:
                count=min(1<<20,remaining);x=a.read(count);y=b.read(count)
                require(len(x)==len(y)==count and x==y,'Actual paired represented bytes differ')
                if meta['dtype']=='BF16':
                    bits=np.frombuffer(x,dtype='<u2')
                    require(not np.any((bits&0x7f80)==0x7f80),'Nonfinite retained BF16 array')
                remaining-=count
            results.append({'name':name,'dtype':meta['dtype'],'shape':meta['shape'],'bytes':size,'byte_exact':True,'BF16_finite':True if width==2 else None})
    return results


def main(job_path,output):
    receipt_path=job_path/'receipt.json';job_file=job_path/'job.json'
    receipt=json.loads(receipt_path.read_text());job=json.loads(job_file.read_text())
    evidence={str(p):sha(p) for p in (receipt_path,job_file,job_path/'launch.json',job_path/'log.txt')}
    require(receipt['label']==job['label'] and receipt['gpus']==job['gpus']==[2],'Wrong physical allocation')
    for path,digest in job['source_sha256'].items():
        archived=job_path/'sources'/digest
        require(sha(archived)==digest,'Archived declared source changed')
        evidence[str(archived)]=digest
    plan_name=next(p for p in job['source_sha256'] if p.endswith('sft31-gpu-input-layout-operation-v1-plan.json'))
    plan=json.loads((job_path/'sources'/job['source_sha256'][plan_name]).read_text())
    require(plan['physical_gpu']==2 and plan['UUID']=='GPU-ef79a5da-b848-4f9d-0757-fef2c475b445','Wrong declared device identity')
    require(plan['timing']['host_state_weights']=={'cold':472,'warm':358},'Wrong retained update mixture')
    base={'schema':'sft31_gpu_input_layout_independent_readout_v1','label':job['label'],'queue_exit_code':receipt['exit_code'],
        'queue_wall_seconds':receipt['wall_seconds'],'evidence_sha256':evidence,'reader_sha256':sha(Path(__file__).resolve()),
        'whole_training_speedup':None,'training_quality':'unmeasured','scope':plan['scope']}
    if receipt['exit_code']!=0 or receipt.get('timed_out'):
        base.update(status='operation_attempt_failed_no_performance_point',decision='Retain failure log; diagnose source/resource before a new admission.',component_timing=None)
    else:
        report_path=job_path/'worker/gpu-input-layout-operation.json'
        report=json.loads(report_path.read_text());evidence[str(report_path)]=sha(report_path)
        require(report['source_sha256']==plan['source_sha256'],'Runtime source map differs')
        require(report['whole_training_speedup'] is None and report['training_quality']=='unmeasured','Invalid whole-training claim')
        for name,digest in report['retained_arrays_sha256'].items():
            path=Path(name);require(path.parent==report_path.parent and sha(path)==digest,'Retained actual array changed')
            evidence[str(path)]=digest
        require(report['peak_host_RSS_bytes']<=8*1024**3 and report['peak_NVML_total_bytes']<=4*1024**3
            and report['peak_Torch_allocated_bytes']<=3*1024**3 and report['parent_work_seconds']<=75,'Observed resource bound exceeded')
        groups=['mlp_layer4','local_qkv_frozen_base_layer4','global_qk_frozen_base_layer5']
        records=report['records'];require(records and [r['group'] for r in records]==groups[:len(records)],'Wrong executed group prefix')
        if not report['early_stopped_not_faster']:require(len(records)==3,'Missing groups without early stop')
        proof=[];timings=[]
        for record in records:
            group=record['group'];expected=2 if group=='mlp_layer4' else 1
            actual=paired_arrays(report_path.parent/(group+'-control-prepared.safetensors'),report_path.parent/(group+'-candidate-prepared.safetensors'))
            require(len(record['layout_checks'])==expected and all(r['final_prepared_q_scales_byte_exact'] for r in record['layout_checks']),'Missing actual layout gate')
            require(len(actual)==expected*2,'Incomplete final prepared arrays')
            require([r['tokens'] for r in record['numerical']]==[1024,2047],'Both numerical geometries not qualified before timing')
            for numeric in record['numerical']:
                tokens=numeric['tokens'];require(numeric['native_output_byte_exact'] and numeric['native_input_VJP_byte_exact'],'Missing numeric byte gate')
                arrays=paired_arrays(report_path.parent/f'{group}-T{tokens}-control-numeric.safetensors',report_path.parent/f'{group}-T{tokens}-candidate-numeric.safetensors')
                require({a['name'] for a in arrays}=={'output','input_vjp'},'Wrong affected signals')
                proof.append({'group':group,'tokens':tokens,'arrays':arrays})
            for arm,state in record['cache'].items():
                native=state['native'];require(not native['CPU_prepared_mirror_enabled'] and native['CPU_prepared_bytes']==0,'Prepared CPU mirrors retained')
                require(native['GPU_current_layer_bytes']<=306561024 and native['CPU_input_layout_bytes']<=306561024,'Original layer bound exceeded')
                if arm=='candidate':
                    rows=state['rowmajor'];require(native['CPU_input_layout_bytes']==0 and rows['host_rowmajor_peak_bytes']<=306561024
                        and not rows['cache_contains_CUDA_tensors'],'Candidate host-row accounting differs')
            for state in record['cache_after_clear'].values():
                native=state['native'];require(native['GPU_projection_entries']==native['CPU_input_layout_bytes']==native['CPU_prepared_bytes']==0
                    and (state['rowmajor'] is None or state['rowmajor']['host_rowmajor_bytes']==0),'Actual cache release failed')
            for proxy in record['weighted_proxies']:
                tokens=proxy['tokens'];summaries={}
                for phase in ('cold','warm'):
                    rows=[r for r in report['timings'] if (r['group'],r['tokens'],r['host_state'])==(group,tokens,phase)]
                    require([r['arm'] for r in rows]==['control','candidate','candidate','control'] and [r['ABBA_position'] for r in rows]==[0,1,2,3],'Missing/incorrect ABBA')
                    for row in rows:
                        require(row['complete_seconds']>0 and math.isfinite(row['complete_seconds']),'Invalid complete-operation wall')
                        require(row['native_counter_delta']['native_repack_calls']==expected,'Unequal forced GPU-cache misses')
                        delta=row['native_counter_delta'] if row['arm']=='control' else row['rowmajor_counter_delta']
                        prefix='CPU_input_layout_' if row['arm']=='control' else 'host_rowmajor_'
                        hit='misses' if phase=='cold' else 'hits';opposite='hits' if phase=='cold' else 'misses'
                        require(delta[prefix+hit]==expected and delta[prefix+opposite]==0,'Host-state mixture did not match declaration')
                        if row['arm']=='candidate':
                            require(delta['logical_uploaded_bytes']==sum(x['unique_checkpoint_input_bytes'] for x in record['layout_checks']),'Unique upload logical bytes differ')
                            require(delta['logical_group_input_bytes']==sum(x['ordered_group_input_bytes'] for x in record['layout_checks']),'Ordered repeatedK logical bytes differ')
                    a=statistics.median(r['complete_seconds'] for r in rows if r['arm']=='control')
                    b=statistics.median(r['complete_seconds'] for r in rows if r['arm']=='candidate')
                    summary=next(r for r in record['ABBA_blocks'] if (r['tokens'],r['host_state'])==(tokens,phase))
                    close(a,summary['control_seconds']);close(b,summary['candidate_seconds']);close(b/a,summary['time_ratio'])
                    summaries[phase]=(a,b);timings.append(dict(summary,group=group))
                a=(472*summaries['cold'][0]+358*summaries['warm'][0])/830
                b=(472*summaries['cold'][1]+358*summaries['warm'][1])/830
                close(a,proxy['control_weighted_proxy_seconds']);close(b,proxy['candidate_weighted_proxy_seconds']);close(b/a,proxy['weighted_proxy_time_ratio'])
                close(summaries['warm'][1]/summaries['warm'][0],proxy['warm_time_ratio'])
                require(proxy['stop_clearly_slower_proxy']==(b/a>=1.01) and proxy['stop_severe_warm_regression']==(proxy['warm_time_ratio']>=1.20),'Wrong predeclared stop rule')
        last=records[-1]['weighted_proxies'][-1]
        require(report['early_stopped_not_faster']==(last['stop_clearly_slower_proxy'] or last['stop_severe_warm_regression']),'Stop/continuation evidence differs')
        base.update(status='actual_operation_bytes_resources_timing_verified',affected_operation_proof=proof,component_timing=timings,
            weighted_proxies=[dict(p,group=r['group']) for r in records for p in r['weighted_proxies']],
            executed_groups=[r['group'] for r in records],unmeasured_groups=groups[len(records):],early_stopped_not_faster=report['early_stopped_not_faster'],
            resources={k:report[k] for k in ('peak_host_RSS_bytes','peak_NVML_total_bytes','peak_Torch_allocated_bytes','parent_work_seconds')},
            cold_scope='Empty host-layout cache; checkpoint/OS pages may be warm. No cold OS/pagecache claim.',
            decision='Park this operation candidate if weighted proxy is clearly slower/severe warm regression. A component win remains provisional; choose full-model integration only from material measured gain and resource evidence.',
            proxy_limit='472/358 retained projection-level mixture is an approximate component screen, not a full training gain estimate.')
    with output.open('x') as stream:json.dump(base,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':base['status'],'label':base['label'],'output':str(output),'GPU_calls':0}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();main(a.job.resolve(),a.output.resolve())
