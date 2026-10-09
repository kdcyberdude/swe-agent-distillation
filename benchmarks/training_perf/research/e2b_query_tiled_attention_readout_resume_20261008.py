"""Default-off CPU assessment of pinned generated-shape attention numerical proof."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

from e2b_query_tiled_attention_operation_resume_20261008 import CASES,POLICY,UUID,require,sha
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
WORKER=HERE/'e2b_query_tiled_attention_operation_resume_20261008.py'


def unique(pairs):
    require(len({k for k,_ in pairs})==len(pairs),'Duplicate JSON key')
    return dict(pairs)


def read(path):return json.loads(Path(path).read_text(),object_pairs_hook=unique)


def pin(link):
    require(sha(link['path'])==link['sha256'],'Immutable admission/evidence changed');return read(link['path'])


def admission(plan):
    b=plan['operation'];require(b is not None,'Exact completed root operation required')
    prep,executed,manifest=[pin(b[k]) for k in ('preparation','admitted_plan','manifest')]
    job=Path(b['job']);launch,receipt=[read(job/n) for n in ('launch.json','receipt.json')]
    require(read(job/'job.json')==manifest and sha(job/'job.json')==launch['job_sha256']==b['manifest']['sha256']
            and job.name==manifest['label']==receipt['label']==plan['expected_job_label'],'Actual queue/manifest differs')
    require(prep['dispatch_allowed'] is False and prep['default_off'] is True
            and executed['dispatch_allowed'] is True and executed['default_off'] is False,'Explicit root operation admission required')
    for k,v in prep.items():
        if k not in ('dispatch_allowed','default_off','hold_reason','source_sha256'):require(executed[k]==v,'Protected numerical contract changed:'+k)
    require({k:v for k,v in executed.items() if k not in prep}==b['root_metadata'],'Exact root metadata differs')
    sources={**prep['source_sha256'],b['preparation']['path']:b['preparation']['sha256'],**b['root_sources']}
    require(executed['source_sha256']==sources and manifest['source_sha256']==launch['source_sha256']==
            {**sources,b['admitted_plan']['path']:b['admitted_plan']['sha256']},'Exact archived source closure differs')
    for digest in set(manifest['source_sha256'].values()):require(sha(job/'sources'/digest)==digest,'Archived source changed')
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(WORKER),'--run','--plan',b['admitted_plan']['path'],'--output','{output}']
    require(manifest['command']==command and launch['command']==receipt['command']==
            [x.replace('{output}',str(job/'worker')) for x in command],'Actual operation argv differs')
    require(manifest['gpus']==launch['gpus']==receipt['gpus']==[1] and launch['uuids']==[UUID]
            and launch['environment']['CUDA_VISIBLE_DEVICES']==UUID and len(launch['cores'])==1
            and manifest['cpu_threads']==manifest['worker_threads']==1 and manifest['max_ram_gib']==16
            and manifest['timeout_seconds']==120 and manifest['max_gpu_memory_mib']=={'1':4096}
            and manifest['kind']=='diagnostic' and manifest['diagnostic_timing'] is True and manifest['environment']=={}
            and all(launch['environment'][key]=='1' for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),
            'Actual oneGPU1/oneCPU/16GiB/120s envelope differs')
    require(receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
            and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=120,'Operation receipt failed')
    require(read(job/'worker/executed-plan.json')==executed,'Actual executed plan differs')
    runtime=read(job/'worker/tiled-attention-operation.json')
    require(runtime['schema']=='e2b_query_tiled_attention_operation_v1' and runtime['completed'] is True
            and runtime['worker_sha256']==sha(WORKER)==executed['worker_sha256']
            and runtime['kernel_sha256']==executed['kernel_sha256']
            and runtime['plan_sha256']==b['admitted_plan']['sha256']
            and runtime['physical_GPU']==1 and runtime['UUID']==UUID and runtime['capability']==[12,0]
            and runtime['CPU_affinity']==launch['cores'] and runtime['torch_threads']==1
            and runtime['precision_flags_all_false'] is True and runtime['Torch_git']=='cf30153c4c131c8164ee7798e5022d810682e2cb'
            and 0<runtime['worker_seconds']<=110 and runtime['peak_RSS_bytes']<=16*2**30
            and runtime['peak_reserved_bytes']<=3.5*2**30 and executed['cases']==CASES and executed['policy']==POLICY
            and runtime['final_GPU_used_MiB']-runtime['baseline_GPU_used_MiB']<=4096
            and runtime['controlled_performance_or_full13187_or_GRPO_or_quality_qualified'] is False
            and runtime['automatic_promotion'] is False,'Actual runtime/precision/policy/scope differs')
    require(len(runtime['inherited_leases'])==len(set(runtime['inherited_leases']))==2
            and all(type(fd) is int and fd>=3 for fd in runtime['inherited_leases']),'Source-bound inherited lease FDs required')
    return job,runtime,receipt


def arrays(path,metadata):
    import numpy as np
    with path.open('rb') as stream:
        count=int.from_bytes(stream.read(8),'little');require(0<count<=8*2**20,'Bounded tensor header required')
        header=json.loads(stream.read(count),object_pairs_hook=unique)
    require(set(header)==set(metadata),'Exact tensor coverage required')
    end=0;result={}
    for key,entry in sorted(header.items(),key=lambda x:x[1]['data_offsets'][0]):
        m=metadata[key];begin,stop=entry['data_offsets'];width=8 if entry['dtype']=='F64' else 2
        require(entry['dtype'] in ('BF16','F64') and entry['dtype']==m['dtype'] and entry['shape']==m['shape']
                and begin==end and stop-begin==math.prod(entry['shape'])*width,'Tensor dtype/shape/extent differs')
        value=np.memmap(path,mode='r',dtype='<f8' if width==8 else '<u2',offset=8+count+begin,shape=tuple(entry['shape']))
        require(hashlib.sha256(memoryview(value)).hexdigest()==m['payload_sha256'],'Full tensor payload changed')
        result[key]=value;end=stop
    require(8+count+end==path.stat().st_size,'Tensor file has hidden tail/gap');return result


def summarize(reference,bits):
    import numpy as np
    from sft31_attention_tail_audit_v1 import values
    source=HERE/'e2b_gelu_product_backward_readout_resume_20261008.py'
    node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='metric')
    namespace={'np':np,'POLICY':{'BF16_ULP_multiplier':1.5,'global_RMS_allowance':1e-6,'row_RMSE_multiplier':.0045}}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source)+':unchanged-metric','exec'),namespace)
    metric=namespace['metric'];dim=reference.shape[-1];ref=np.asarray(reference).reshape(-1,dim);bits=bits.reshape(-1,dim)
    rms=float(np.sqrt(np.mean(ref*ref)));fails=rows=zero_errors=floor_mismatches=0;squares=floor_squares=0.;maxerror=maxratio=0.;outliers=[];row_ratios=[]
    bins=np.array([0.,.25,.5,1.,1.5,2.,4.,16.,np.inf]);hist=np.zeros(len(bins)-1,dtype=np.int64);top=[]
    require(np.isfinite(ref).all(),'F64 reference nonfinite')
    for begin in range(0,len(ref),64):
        r=ref[begin:begin+64];b=np.asarray(bits[begin:begin+64]);actual=values(b);require(np.isfinite(actual).all(),'BF16 output nonfinite')
        m=metric(r,actual,b,rms);fails+=int(m['violations'].sum());rows+=int(m['row_violations'].sum())
        zero_errors+=int(((m['row_rms']==0)&(m['row_rmse']!=0)).sum());floor_mismatches+=int(m['floor_mismatches'].sum())
        squares+=float(np.sum((actual-r)**2));floor_squares+=float(np.sum(m['floor_error']**2))
        maxerror=max(maxerror,float(m['delta'].max()))
        ratios=np.divide(m['delta'],m['budget'],out=np.zeros_like(m['delta']),where=m['budget']!=0)
        maxratio=max(maxratio,float(ratios.max()));row_ratios.extend(np.divide(m['row_rmse'],m['row_rms'],out=np.zeros_like(m['row_rms']),where=m['row_rms']!=0).tolist())
        hist+=np.histogram(ratios,bins)[0]
        selected=np.argpartition(m['delta'].ravel(),-min(16,m['delta'].size))[-min(16,m['delta'].size):]
        for position in selected:
            row,feature=np.unravel_index(position,m['delta'].shape)
            top.append({'flat_row':begin+int(row),'feature':int(feature),'reference64':float(r[row,feature]),
                'actual':float(actual[row,feature]),'absolute_error':float(m['delta'][row,feature]),
                'coordinate_budget':float(m['budget'][row,feature])})
        top=sorted(top,key=lambda x:x['absolute_error'],reverse=True)[:16]
        for row,feature in np.argwhere(m['violations'])[:max(0,32-len(outliers))]:
            outliers.append({'flat_row':begin+int(row),'feature':int(feature),'reference64':float(r[row,feature]),
                'actual':float(actual[row,feature]),'BF16_bits':int(b[row,feature]),'absolute_error':float(m['delta'][row,feature]),
                'coordinate_budget':float(m['budget'][row,feature])})
    denominator=float(np.sum(ref*ref))
    return {'elements':ref.size,'reference_RMS':rms,'coordinate_failures':fails,'each_row_failures':rows,
        'nonzero_error_on_exact_zero_rows':zero_errors,'max_absolute_error':maxerror,'max_budget_ratio':maxratio,
        'relative_L2':math.sqrt(squares/denominator) if denominator else (0. if squares==0 else None),
        'direct_BF16_floor_relative_L2':math.sqrt(floor_squares/denominator) if denominator else 0.,
        'direct_BF16_floor_bit_mismatches_diagnostic':floor_mismatches,
        'row_relative_RMSE_percentiles':dict(zip(('p50','p95','p99','max'),np.quantile(row_ratios,(.5,.95,.99,1)).tolist())),
        'error_over_budget_histogram':{'upper_edges':[.25,.5,1.,1.5,2.,4.,16.,None],'counts':hist.tolist()},
        'largest16_absolute_errors':top,
        'first32_strict_outliers':outliers,'coordinate_and_each_row_gates_pass':fails==rows==zero_errors==0}


def assess(plan):
    import numpy as np
    from sft31_attention_tail_audit_v1 import values
    job,runtime,receipt=admission(plan);cases=[]
    require(len(runtime['cases'])==len(CASES),'Missing operation case')
    for index,(stage,case) in enumerate(zip(runtime['cases'],CASES)):
        name,tokens,dim,window=case
        require([stage['case'],stage['tokens'],stage['head_dim'],stage['window']]==case and stage['seed']==731800+index
                and stage['generated_inputs_not_model_capture'] is True and stage['same_represented_inputs_and_incoming_all_arms'] is True,
                'Original generated case/input scope changed')
        require(stage['reference_arithmetic']=='F64_full_row_QK_softmax_AV_autograd_shared_GQA8', 'Full original reference contract differs')
        ledgers=stage['arm_call_ledgers']
        require(set(ledgers)=={'native','candidate','candidate_repeat'} and all(len(v)==1 for v in ledgers.values()),
                'Exactly one full attention invocation per arm required')
        for arm,entries in ledgers.items():
            call=entries[0]
            require(call['Q_shape']==[1,8,tokens,dim] and call['K_shape']==call['V_shape']==[1,1,tokens,dim]
                    and call['mask_shape']==[1,1,tokens,tokens] and call['mask_dtype']=='torch.bfloat16'
                    and call['head_dim']==dim and call['GQA_groups']==8 and call['scale']==1. and call['dropout']==0.
                    and call['sliding_window']==window, 'Actual native/tiled attention geometry differs')
            if arm!='native':
                require(call['query_tile']==512 and call['planned_query_tiles']==math.ceil(tokens/512)
                        and call['F32_shared_casts_outside_tiles'] is True and call['probability_exported'] is False
                        and call['nested_nonreentrant_tile_checkpoint'] is True, 'Actual tiled precision/checkpoint witness differs')
        require(stage['proof']['path']==str(job/'worker'/(name+'.safetensors')) and sha(stage['proof']['path'])==stage['proof']['sha256'],'Actual proof changed')
        data=arrays(Path(stage['proof']['path']),stage['tensors'])
        expected={'input.Q':(1,8,tokens,dim),'input.K':(1,1,tokens,dim),'input.V':(1,1,tokens,dim),
                  'input.gY':(1,tokens,8,dim),'input.mask':(1,1,tokens,tokens)}
        for arm in ('native','candidate','candidate_repeat','reference64'):
            expected.update({arm+'.Y':(1,tokens,8,dim),arm+'.gQ':(1,8,tokens,dim),arm+'.gK':(1,1,tokens,dim),arm+'.gV':(1,1,tokens,dim)})
        require(set(data)==set(expected) and all(tuple(data[k].shape)==shape for k,shape in expected.items()),'Full Y/Q/shared-KV coverage differs')
        for k in expected:require(stage['tensors'][k]['dtype']==('F64' if k.startswith('reference64.') else 'BF16'),'Declared reference/output precision differs')
        for key in ('input.Q','input.K','input.V','input.gY'):require(np.isfinite(values(data[key])).all(),'Represented operand/incoming nonfinite')
        rows=np.arange(tokens)[:,None];cols=np.arange(tokens)[None,:];allowed=cols<=rows
        if window is not None:allowed&=(rows-cols)<window
        require(np.array_equal(data['input.mask'][0,0],np.where(allowed,0,0xff7f).astype('<u2')),'Original causal/local additive BF16 mask differs')
        metrics={arm+'.'+key:summarize(data['reference64.'+key],data[arm+'.'+key])
                 for arm in ('native','candidate','candidate_repeat') for key in ('Y','gQ','gK','gV')}
        repeat=all(np.array_equal(data['candidate.'+key],data['candidate_repeat.'+key]) for key in ('Y','gQ','gK','gV'))
        cases.append({'case':name,'metrics':metrics,'candidate_repeat_full_bytes_exact':repeat,
            'native_candidate_unequal_bits_diagnostic':{key:int(np.count_nonzero(data['native.'+key]!=data['candidate.'+key])) for key in ('Y','gQ','gK','gV')},
            'all_required_gates_pass':repeat and all(m['coordinate_and_each_row_gates_pass'] for m in metrics.values())})
    passed=all(case['all_required_gates_pass'] for case in cases)
    return {'schema':'e2b_query_tiled_attention_independent_numerical_readout_v1',
        'status':'GENERATED_CASES_NATIVE_AND_TILED_NUMERICALLY_QUALIFIED' if passed else 'GENERATED_CASE_STRICT_FAILURE_RETAINED',
        'operation':plan['operation'],'GPU_receipt':receipt,'policy':POLICY,'cases':cases,
        'all_required_generated_operation_gates_pass':passed,'actual_model13187_numerically_qualified':False,
        'reference_scope':'Source-pinned F64 full-row eager/autograd on exact stored BF16 operands/incoming; no independent CPU full-contraction recompute. Direct F64 BF16 rounding floor remains diagnostic.',
        'original8192_learner_admission_unchanged':True,'controlled_performance_or_GRPO_update_or_quality_qualified':False,'automatic_promotion':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print(json.dumps({'dispatch_admitted':False,'GPU_framework_calls':0}));return
    require(args.plan and args.output and not args.output.exists(),'Fresh root CPU admission/output required')
    plan=read(args.plan);require(plan['dispatch_admitted'] is True and plan['default_off'] is False
        and plan['reader_sha256']==sha(__file__) and len(os.sched_getaffinity(0))==1,'Exact bounded CPU reader admission required')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'CPU reader source changed:'+path)
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Numerical reader110s')));signal.setitimer(signal.ITIMER_REAL,110)
    result=assess(plan);result['CPU']={'wall_seconds':time.monotonic()-began,'affinity':sorted(os.sched_getaffinity(0)),
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_framework_calls':0}
    require(result['CPU']['wall_seconds']<=110 and result['CPU']['peak_RSS_bytes']<=2*2**30,'CPU cost/RAM exceeded')
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':main()
