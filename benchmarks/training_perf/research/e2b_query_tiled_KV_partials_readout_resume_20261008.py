"""Default-off shared-KV FP32-reduction diagnosis; preserve every original strict failure."""
import argparse
import ast
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import resource
import signal
import time
import e2b_query_tiled_attention_readout_resume_20261008 as basis
import e2b_query_tiled_KV_partials_operation_resume_20261008 as worker

HERE=Path(__file__).resolve().parent
ROOT=basis.ROOT
summarize=basis.summarize
WORKER=Path(worker.__file__).resolve()
BASIS_SHA='e2af8deeb056e95e9de8fc2efea923f67b75f6281fccf872303d078c94e850f3'
sha,require,read,pin=worker.sha,worker.require,basis.read,basis.pin
CASES,POLICY,UUID=worker.CASES,worker.POLICY,worker.UUID


def function(name,replacements):
    require(sha(basis.__file__)==BASIS_SHA,'Original admission/header/metric source changed')
    raw=Path(basis.__file__).read_text();node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name==name)
    code=ast.get_source_segment(raw,node)
    for before,after in replacements:code=worker.replace(code,before,after)
    scope={**vars(basis),'WORKER':WORKER};exec(compile(code,__file__+':unchanged-'+name+'-declared-extension','exec'),scope)
    return scope[name]


def admission(plan):
    return function('admission',[("'worker/tiled-attention-operation.json'","'worker/shared-KV-partials-operation.json'"),
        ("'e2b_query_tiled_attention_operation_v1'","'e2b_query_tiled_shared_KV_partials_operation_v1'")])(plan)


def arrays(path,metadata):
    return function('arrays',[("width=8 if entry['dtype']=='F64' else 2","width={'F64':8,'F32':4,'BF16':2}.get(entry['dtype'],0)"),
        ("('BF16','F64')","('BF16','F32','F64')"),
        ("'<f8' if width==8 else '<u2'","'<f8' if width==8 else '<f4' if width==4 else '<u2'")])(path,metadata)


def targeted(original,new,arm,target):
    import numpy as np
    from sft31_attention_tail_audit_v1 import values
    from sft31_sdpa_fp64_reference_v1 import rounding
    from e2b_compact_dyadic_floor_resume_20261008 import rne_dyadic
    key,feature,output=target['key'],target['feature'],target['output']
    partial=np.asarray(new[arm+'.expanded_'+output+'32'])[0,:,key,feature]
    actual_shared=float(new[arm+'.shared_'+output+'32'][0,0,key,feature])
    exact=sum((Fraction.from_float(float(x)) for x in partial),Fraction())
    exact_bits=rne_dyadic(exact.numerator,-(exact.denominator.bit_length()-1))
    exact_rounded=float(values(np.array([exact_bits],dtype=np.uint16))[0]);sum64=math.fsum(map(float,partial))
    ref=np.asarray(original['reference64.'+output]);r=float(ref[0,0,key,feature]);rms=float(np.sqrt(np.mean(ref*ref)))
    _,ref_bits,spacing=rounding(np.array([r]));budget=1.5*float(spacing[0])+1e-6*rms
    emitted=float(values(new[arm+'.'+output][0,0,key,feature:feature+1])[0]);condition=(sum(abs(float(x)) for x in partial)/abs(sum64)) if sum64 else None
    return {'target':target,'arm':arm,'actual_expanded_FP32_head_partials':list(map(float,partial)),
        'actual_shared_FP32_after_repeat_reduce':actual_shared,'same_partial_F64_fsum':sum64,
        'same_partial_exact_dyadic_sum':{'numerator':str(exact.numerator),'denominator_power_two':exact.denominator.bit_length()-1},
        'same_partial_exact_BF16_RNE_bits':exact_bits,'same_partial_exact_BF16_RNE_value':exact_rounded,
        'actual_FP32_final_reduce_minus_same_partial_F64_sum':actual_shared-sum64,
        'original_ideal_reference64':r,'original_reference_BF16_RNE_floor_bits':int(ref_bits[0]),'original_coordinate_budget':budget,
        'emitted_original_BF16':emitted,'emitted_original_error':abs(emitted-r),'emitted_original_strict_pass':abs(emitted-r)<=budget,
        'same_partial_F64_final_reduce_BF16_error':abs(exact_rounded-r),
        'same_partial_F64_final_reduce_original_strict_pass':abs(exact_rounded-r)<=budget,
        'same_partial_sum_upstream_error_before_final_head_reduction':sum64-r,
        'actual_partial_head_condition_absolute_over_signed':condition,
        'causal_scope':'The final shared-head FP32 reduction is directly observed. Partial values already include any tiled FP32 accumulation and upstream probability/QK/dP/delta/contraction errors; these are not separately isolated.'}


def assess(plan):
    import numpy as np
    from sft31_sdpa_fp64_reference_v1 import rounding
    job,runtime,receipt=admission(plan);executed=read(plan['operation']['admitted_plan']['path'])
    prior_cases=worker.prior(executed);cases=[]
    require(len(runtime['cases'])==4,'All four original cases required')
    for stage,oldstage,case in zip(runtime['cases'],prior_cases,CASES):
        name,tokens,dim,window=case
        require([stage['case'],stage['tokens'],stage['head_dim'],stage['window']]==case
                and stage['seed']==oldstage['seed'] and stage['original_represented_proof']==oldstage['proof']
                and stage['generated_inputs_not_model_capture'] is True and stage['same_represented_inputs_and_incoming_all_arms'] is True,
                'Original represented-input/case source differs')
        require(stage['proof']['path']==str(job/'worker'/(name+'.safetensors')) and sha(stage['proof']['path'])==stage['proof']['sha256'],
                'Actual new proof changed')
        original=basis.arrays(Path(oldstage['proof']['path']),oldstage['tensors']);new=arrays(Path(stage['proof']['path']),stage['tensors'])
        expected={}
        for arm in ('native','candidate','candidate_repeat'):
            expected.update({arm+'.Y':('BF16',(1,tokens,8,dim)),arm+'.gQ':('BF16',(1,8,tokens,dim)),
                arm+'.gK':('BF16',(1,1,tokens,dim)),arm+'.gV':('BF16',(1,1,tokens,dim))})
            for key in ('gK32','gV32'):
                expected[arm+'.expanded_'+key]=('F32',(1,8,tokens,dim));expected[arm+'.shared_'+key]=('F32',(1,1,tokens,dim))
        require(set(new)==set(expected) and all(stage['tensors'][k]['dtype']==dtype and tuple(new[k].shape)==shape
                for k,(dtype,shape) in expected.items()),'Full original BF16 and F32 partial coverage differs')
        byte_checks={k:bool(np.array_equal(new[k],original[k])) for k,(dtype,_) in expected.items() if dtype=='BF16'}
        require(all(byte_checks.values()),'Passive hooks changed fresh original represented BF16 outputs/leaf gradients')
        metrics={};hybrids={};diagnostics=[]
        for arm in ('native','candidate','candidate_repeat'):
            require(len(stage['arm_call_ledgers'][arm])==1 and stage['arm_call_ledgers'][arm]==oldstage['arm_call_ledgers'][arm],
                    'Original native/tiled invocation/precision/checkpoint witness changed')
            observed=stage['partial_observer_ledgers'][arm]
            require(observed['original_repeat_kv_restored'] is True and len(observed['calls'])==2 and len(observed['callbacks'])==4
                    and {c['name'] for c in observed['callbacks']}=={'expanded_gK32','expanded_gV32','shared_gK32','shared_gV32'}
                    and all(c['dtype']=='F32' and c['callback_returned_None'] is True for c in observed['callbacks']),
                    'Actual passive callback/restoration scope differs')
            for key in ('Y','gQ','gK','gV'):metrics[arm+'.'+key]=basis.summarize(original['reference64.'+key],new[arm+'.'+key])
            for key in ('gK','gV'):
                expanded=np.asarray(new[arm+'.expanded_'+key+'32']);shared=np.asarray(new[arm+'.shared_'+key+'32'])
                require(np.isfinite(expanded).all() and np.isfinite(shared).all(),'Actual FP32 partial nonfinite')
                _,shared_bits,_=rounding(shared.astype(np.float64))
                require(np.array_equal(shared_bits,new[arm+'.'+key]),'Actual shared FP32 gradient does not reproduce emitted BF16 leaf rounding')
                head_sum=np.sum(expanded.astype(np.float64),axis=1,keepdims=True);_,hybrid_bits,_=rounding(head_sum)
                hybrids[arm+'.'+key]=basis.summarize(original['reference64.'+key],hybrid_bits)
                for target in worker.TARGETS:
                    if target['case']==name and target['output']==key:diagnostics.append(targeted(original,new,arm,target))
        cases.append({'case':name,'fresh_original_full_BF16_byte_checks':byte_checks,'original_full_strict_metrics':metrics,
            'same_partial_F64_head_sum_BF16_diagnostic_metrics':hybrids,'fixed_coordinate_diagnostics':diagnostics,
            'same_partial_F64_full_array_precision':'NumPy F64 sum of exactly represented F32 partials; targeted coordinates additionally use exact dyadic BF16 RNE. No universal exact full-array sum or tolerance exception is claimed.'})
    return {'schema':'e2b_query_tiled_KV_partials_independent_readout_v1','status':'SAME_INPUT_PASSIVE_KV_PARTIAL_DIAGNOSTIC_RETAINED',
        'operation':plan['operation'],'GPU_receipt':receipt,'original_strict_failure':{'path':str(worker.OLD_RESULT),'sha256':worker.OLD_RESULT_SHA},
        'policy':POLICY,'cases':cases,'passive_original_outputs_and_leaf_gradients_full_bytes_unchanged':True,
        'original_strict_failure_reinterpreted_or_relaxed':False,'candidate_qualified':False,'actual13187_numerical_or_learner8192_or_training_admitted':False,
        'full_F64_head_sum_hybrid_is_diagnostic_only':True,'controlled_performance_or_GRPO_update_or_quality_qualified':False,'automatic_promotion':False}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"dispatch_admitted":false,"GPU_framework_calls":0}');return
    require(a.plan and a.output and not a.output.exists(),'Fresh explicit CPU plan/output required');plan=read(a.plan)
    require(plan['dispatch_admitted'] is True and plan['default_off'] is False and plan['reader_sha256']==sha(__file__)
        and len(os.sched_getaffinity(0))==1,'Exact oneCPU reader admission required')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Pinned CPU source changed')
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('KV partial reader110s')));signal.setitimer(signal.ITIMER_REAL,110)
    result=assess(plan);result['CPU']={'wall_seconds':time.monotonic()-began,'affinity':sorted(os.sched_getaffinity(0)),
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_framework_calls':0}
    require(result['CPU']['wall_seconds']<=110 and result['CPU']['peak_RSS_bytes']<=2*2**30,'Bounded CPU reader failed')
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    signal.setitimer(signal.ITIMER_REAL,0)

if __name__=='__main__':main()
