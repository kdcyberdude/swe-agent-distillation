"""Fixed2 retained-gradient conditioning; no GPU or native-algorithm inference."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time
import numpy as np
from e2b_query_tiled_attention_readout_resume_20261008 import arrays
from sft31_attention_tail_audit_v1 import values,ordered
from sft31_sdpa_fp64_reference_v1 import rounding

HERE=Path(__file__).resolve().parent
TARGETS=[{'case':'local1025','output':'gV','key':78,'feature':80},
         {'case':'global1025','output':'gK','key':46,'feature':38}]
RESULT=HERE/'e2b-query-tiled-attention-readout-resume-20261008-result-v1.json'
RESULT_SHA='3eeff590c22e6a953b4203f215dbc5ccbeb1b745a346392f52c609ad8f2f4b12'


def require(ok,message):
    if not ok:raise ValueError(message)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())


def coordinate_terms(data,stage,target):
    """Same represented BF16 inputs; ideal normalized F64 softmax gradient terms."""
    t,d,key,feature=stage['tokens'],stage['head_dim'],target['key'],target['feature']
    window=stage['window'];start=key;stop=t if window is None else min(t,key+window)
    k=values(data['input.K'][0,0]);v=values(data['input.V'][0,0]);terms=[];per_head=[];tiles={};delta_condition=[]
    for head in range(8):
        chunks=[]
        for begin in range(start,stop,128):
            end=min(begin+128,stop);q=values(data['input.Q'][0,head,begin:end]);gy=values(data['input.gY'][0,begin:end,head])
            score=q@k.T+values(data['input.mask'][0,0,begin:end]);score-=score.max(axis=1,keepdims=True)
            exp=np.exp(score);p=exp/exp.sum(axis=1,keepdims=True)
            if target['output']=='gV':block=p[:,key]*gy[:,feature]
            else:
                dp=gy@v.T;weighted=p*dp
                delta=np.array([math.fsum(row) for row in weighted],dtype=np.float64)
                gap=dp[:,key]-delta
                block=p[:,key]*gap*q[:,feature]
                delta_condition.extend(np.divide(np.abs(dp[:,key])+np.abs(delta),np.abs(gap),
                    out=np.full_like(gap,np.inf),where=gap!=0).tolist())
            chunks.extend(block.tolist())
            for query,value in enumerate(block,begin):tiles.setdefault(query//512,[]).append(float(value))
        headsum=math.fsum(chunks);headabs=math.fsum(abs(x) for x in chunks)
        per_head.append({'head':head,'signed_sum64':headsum,'absolute_sum64':headabs,'terms':len(chunks)})
        terms.extend(chunks)
    total=math.fsum(terms);absolute=math.fsum(abs(x) for x in terms)
    return {'signed_sum64':total,'absolute_sum64':absolute,'active_terms':len(terms),
        'condition_absolute_over_signed':absolute/abs(total) if total else None,'active_query_interval':[start,stop],
        'per_head':per_head,'query512_tile_signed_sums':[
            {'tile_index':tile,'signed_sum64':math.fsum(x),'absolute_sum64':math.fsum(abs(a) for a in x),'terms':len(x)}
            for tile,x in sorted(tiles.items())],
        'dP_minus_delta_condition_percentiles':None if not delta_condition else dict(zip(('p50','p95','p99','max'),
            [float(x) if math.isfinite(x) else None for x in np.quantile(delta_condition,(.5,.95,.99,1))]))}


def run(plan,output):
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Conditioning110s')));signal.setitimer(signal.ITIMER_REAL,110)
    require(plan['targets']==TARGETS and plan['source_sha256'][str(Path(__file__).resolve())]==sha(__file__)
        and len(os.sched_getaffinity(0))==1 and plan['strict_budgets_or_original8192_modified'] is False,'Exact bounded conditioning contract required')
    require(sha(RESULT)==RESULT_SHA,'Earned strictfail report changed');earned=read(RESULT)
    runtime=read(plan['runtime']['path']);require(sha(plan['runtime']['path'])==plan['runtime']['sha256'],'Source-bound operation runtime changed')
    answers=[]
    for target in TARGETS:
        stage=next(x for x in runtime['cases'] if x['case']==target['case']);summary=next(x for x in earned['cases'] if x['case']==target['case'])
        require(sha(stage['proof']['path'])==stage['proof']['sha256'],'Original represented input/output proof changed')
        data=arrays(Path(stage['proof']['path']),stage['tensors']);reference=float(data['reference64.'+target['output']][0,0,target['key'],target['feature']])
        rms=summary['metrics']['native.'+target['output']]['reference_RMS'];condition=coordinate_terms(data,stage,target)
        floor,bits,spacing=rounding(np.array([reference],dtype=np.float64));floor,bits,spacing=float(floor[0]),int(bits[0]),float(spacing[0])
        bound=128*abs(float(np.spacing(np.float64(reference))))+1e-11*rms
        require(abs(condition['signed_sum64']-reference)<=bound,'Sparse scalar idealmath/source mapping does not reproduce earned F64 reference')
        arms={}
        for arm in ('native','candidate','candidate_repeat'):
            actualbits=int(data[arm+'.'+target['output']][0,0,target['key'],target['feature']]);actual=float(values(np.array([actualbits],dtype=np.uint16))[0]);error=abs(actual-reference);budget=1.5*spacing+1e-6*rms
            arms[arm]={'BF16_bits':actualbits,'value':actual,'absolute_error':error,'original_coordinate_budget':budget,
                'original_coordinate_pass':error<=budget,'signed_steps_from_direct_BF16_floor':int(ordered(np.array([actualbits],dtype=np.uint16))[0]-ordered(np.array([bits],dtype=np.uint16))[0]),
                'error_over_original_budget':error/budget,'deviation_from_direct_RNE_floor':abs(actual-floor)}
        n=condition['active_terms'];u=2**-24;gamma=(n*u)/(1-n*u)
        answers.append({'target':target,'stored_reference64':reference,'sparse_source_bound_reference_reproduction_error':abs(condition['signed_sum64']-reference),
            'reference_reproduction_mapping_diagnostic_bound':bound,'direct_BF16_RNE_floor':{'value':floor,'bits':bits,'absolute_error':abs(floor-reference),'ULP_spacing':spacing},
            'ideal_gradient_conditioning':condition,'arms':arms,'conditional_final_FP32_sum_only':{'gamma_n':gamma,'term_count':n,
                'gamma_n_times_ideal_absolute_sum':gamma*condition['absolute_sum64'],
                'qualification_bound':False,'assumptions_not_proven':['Actual native/tiled roundedP and dP/softmax derivative terms equal idealF64 reference terms.',
                    'Actual CUDA contraction/reduction order and number of FP32 operations; no tree/algorithm inferred.',
                    'Probability/normalization/dP/delta and upstream dot product errors excluded from this isolated finalsum diagnostic.']}})
    result={'schema':'e2b_tiled_fixed_KV_coordinate_conditioning_v1','status':'RETAINED_IDEAL_TERM_CONDITIONING_DIAGNOSTIC',
        'plan':plan,'earned_original_strictfail':{'path':str(RESULT),'sha256':RESULT_SHA},'targets':answers,
        'source_bound_cost':'Only2gradient coordinates reconstructed from originalrepresented inputs; allallowedquery/head terms and fullrow normalization retained. No full Y/gQ/KV reference output regenerated.',
        'original_strict_qualified':False,'tiling_integrated_or8192_admitted':False,'wholemodel_GRPO_or_quality_qualified':False,
        'next_decision':'If cancellation is strong, isolate actual native/tiled expanded-F32 K/V incoming gradients BEFORE sharedheadsum and compare unchanged emittedBF16 leafbytes. An F64 final sharedsum control can distinguish finalreduction from probability/contraction errors. Neither fewer failures nor a conditional gamma bound qualifies originalbudget; no newtolerance.',
        'CPU':{'wall_seconds':time.monotonic()-began,'affinity':sorted(os.sched_getaffinity(0)),
            'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'math_threads':1,'GPU_framework_model_HTTP_calls':0}}
    require(result['CPU']['wall_seconds']<=110 and result['CPU']['peak_RSS_bytes']<=2*2**30,'Cost/RAM cap exceeded')
    with output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(result['CPU']))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"dispatch_admitted":false,"GPU_framework_calls":0}')
    else:require(a.plan and a.output and not a.output.exists(),'Fresh exactconditioning plan/output required');run(read(a.plan),a.output)
