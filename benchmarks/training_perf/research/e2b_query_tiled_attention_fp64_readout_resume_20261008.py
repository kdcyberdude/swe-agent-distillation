"""Default-off F64 tiled precision assessment; unchanged full coordinate/row budgets."""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import resource
import signal
import time
import e2b_query_tiled_attention_readout_resume_20261008 as basis
import e2b_query_tiled_attention_fp64_operation_resume_20261008 as worker

HERE=Path(__file__).resolve().parent;ROOT=basis.ROOT;WORKER=Path(worker.__file__).resolve()
BASIS_SHA='e2af8deeb056e95e9de8fc2efea923f67b75f6281fccf872303d078c94e850f3'
sha,require,read,pin=worker.sha,worker.require,basis.read,basis.pin
CASES,POLICY,UUID=worker.CASES,worker.POLICY,worker.UUID
arrays,summarize=basis.arrays,basis.summarize


def admission(plan):
    require(sha(basis.__file__)==BASIS_SHA,'Original resource/archive admission changed')
    raw=Path(basis.__file__).read_text();node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='admission')
    code=ast.get_source_segment(raw,node)
    for before,after in [("'worker/tiled-attention-operation.json'","'worker/fp64-tiled-attention-operation.json'"),
                         ("'e2b_query_tiled_attention_operation_v1'","'e2b_query_tiled_attention_fp64_operation_v1'")]:
        code=worker.replace(code,before,after)
    scope={**vars(basis),'WORKER':WORKER};exec(compile(code,__file__+':original-admission-new-source-route','exec'),scope)
    return scope['admission'](plan)


def case_metrics(stage,oldstage,data,original,case):
    import numpy as np
    from sft31_attention_tail_audit_v1 import values
    name,tokens,dim,window=case
    require([stage['case'],stage['tokens'],stage['head_dim'],stage['window']]==case
            and stage['seed']==oldstage['seed'] and stage['original_represented_proof']==oldstage['proof']
            and stage['generated_inputs_not_model_capture'] is True and stage['same_represented_inputs_and_incoming_all_arms'] is True
            and stage['reference_arithmetic']=='Reuse pinned original full-row F64 reference; no new full-reference contraction',
            'Original fixture/reference/case scope differs')
    expected={'input.Q':(1,8,tokens,dim),'input.K':(1,1,tokens,dim),'input.V':(1,1,tokens,dim),
              'input.gY':(1,tokens,8,dim),'input.mask':(1,1,tokens,tokens)}
    for arm in worker.ARMS:
        expected.update({arm+'.Y':(1,tokens,8,dim),arm+'.gQ':(1,8,tokens,dim),
                         arm+'.gK':(1,1,tokens,dim),arm+'.gV':(1,1,tokens,dim)})
    require(set(data)==set(expected) and all(tuple(data[k].shape)==shape and stage['tensors'][k]['dtype']=='BF16'
            for k,shape in expected.items()),'Full original input/output/shared-gradient coverage differs')
    fixture_checks={k:bool(np.array_equal(data[k],original[k])) for k in expected if k.startswith('input.')}
    require(all(fixture_checks.values()),'Actually consumed represented inputs/incoming/mask changed')
    for k in ('input.Q','input.K','input.V','input.gY'):require(np.isfinite(values(data[k])).all(),'Represented operand/incoming nonfinite')
    rows=np.arange(tokens)[:,None];cols=np.arange(tokens)[None,:];allowed=cols<=rows
    if window is not None:allowed&=(rows-cols)<window
    require(np.array_equal(data['input.mask'][0,0],np.where(allowed,0,0xff7f).astype('<u2')),'Original causal/window mask differs')
    ledgers=stage['arm_call_ledgers'];require(set(ledgers)==set(worker.ARMS) and all(len(v)==1 for v in ledgers.values()),
                                               'Exactly one complete candidate invocation per arm required')
    for entries in ledgers.values():
        call=entries[0]
        require(call['Q_shape']==[1,8,tokens,dim] and call['K_shape']==call['V_shape']==[1,1,tokens,dim]
                and call['mask_shape']==[1,1,tokens,tokens] and call['mask_dtype']=='torch.bfloat16'
                and call['head_dim']==dim and call['GQA_groups']==8 and call['scale']==1. and call['dropout']==0.
                and call['sliding_window']==window and call['query_tile']==512
                and call['planned_query_tiles']==math.ceil(tokens/512) and call['F64_shared_casts_outside_tiles'] is True
                and call['probability_exported'] is False and call['nested_nonreentrant_tile_checkpoint'] is True,
                'Actual F64 full-key/query512/shared accumulation/checkpoint witness differs')
    metrics={arm+'.'+key:summarize(original['reference64.'+key],data[arm+'.'+key])
             for arm in worker.ARMS for key in ('Y','gQ','gK','gV')}
    repeat={key:bool(np.array_equal(data[worker.ARMS[0]+'.'+key],data[worker.ARMS[1]+'.'+key])) for key in ('Y','gQ','gK','gV')}
    return {'case':name,'represented_fixture_full_bytes_unchanged':fixture_checks,'metrics':metrics,
            'candidate_repeat_full_bytes_exact_diagnostic':repeat,
            'all_candidate_original_accuracy_gates_pass':all(m['coordinate_and_each_row_gates_pass'] for m in metrics.values()),
            'repeatability_is_separate_from_accuracy':True}


def assess(plan):
    job,runtime,receipt=admission(plan);executed=read(plan['operation']['admitted_plan']['path'])
    prior_cases=worker.prior(executed);cases=[];earned=read(worker.OLD_RESULT)
    require(len(runtime['cases'])==4,'All four retained cases required')
    for stage,oldstage,case,old_verdict in zip(runtime['cases'],prior_cases,CASES,earned['cases']):
        require(stage['proof']['path']==str(job/'worker'/(case[0]+'.safetensors')) and sha(stage['proof']['path'])==stage['proof']['sha256'],
                'Actual new proof changed')
        original=arrays(Path(oldstage['proof']['path']),oldstage['tensors']);data=arrays(Path(stage['proof']['path']),stage['tensors'])
        result=case_metrics(stage,oldstage,data,original,case)
        require(old_verdict['case']==case[0],'Earned old verdict case changed')
        result['retained_original_native_F32_tiled_metrics']=old_verdict['metrics'];cases.append(result)
    passed=all(c['all_candidate_original_accuracy_gates_pass'] for c in cases)
    return {'schema':'e2b_query_tiled_attention_fp64_independent_readout_v1',
        'status':'RETAINED_CASES_F64_TILED_ACCURACY_CONTROL_PASS' if passed else 'RETAINED_CASE_F64_TILED_STRICT_FAILURE_RETAINED',
        'operation':plan['operation'],'GPU_receipt':receipt,'policy':POLICY,'cases':cases,
        'all_original_generated_operation_accuracy_gates_pass':passed,
        'original_strict_failure':{'path':str(worker.OLD_RESULT),'sha256':worker.OLD_RESULT_SHA},
        'original_failures_reinterpreted_or_budgets_relaxed':False,'original_native_or_F32_candidate_rerun':False,
        'reference_scope':'Reuse exact original full-row F64 eager/autograd references on pinned stored BF16 inputs/incoming; no new complete reference contraction.',
        'candidate_scope':'Complete F64 tiled QK/softmax/AV and backward, F64 outer/shared accumulation then BF16 original output/leaf boundaries; expensive accuracy control.',
        'repeatability_is_separate_from_accuracy':True,'actual_model13187_numerically_qualified':False,
        'original8192_learner_admission_unchanged':True,'controlled_performance_or_GRPO_update_or_quality_qualified':False,'automatic_promotion':False}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"dispatch_admitted":false,"GPU_framework_calls":0}');return
    require(a.plan and a.output and not a.output.exists(),'Fresh explicit CPU plan/output required');plan=read(a.plan)
    require(plan['dispatch_admitted'] is True and plan['default_off'] is False and plan['reader_sha256']==sha(__file__)
            and len(os.sched_getaffinity(0))==1,'Exact oneCPU reader admission required')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in
            ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'NoCUDA/single-thread CPU environment required')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Pinned CPU source changed')
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('F64 tiled reader110s')));signal.setitimer(signal.ITIMER_REAL,110)
    result=assess(plan);result['CPU']={'wall_seconds':time.monotonic()-began,'affinity':sorted(os.sched_getaffinity(0)),
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_framework_calls':0}
    require(result['CPU']['wall_seconds']<=110 and result['CPU']['peak_RSS_bytes']<=2*2**30,'Bounded CPU reader failed')
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    signal.setitimer(signal.ITIMER_REAL,0)

if __name__=='__main__':main()
