"""Default-off F64 normalization of retained represented scores, without QK/GEMM recompute."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

from sft31_probability_path_stats_readout_resume_20261008 import HERE,ROOT,require,read,sha,array,header,header_contract,expected_shapes

PREP=HERE/'sft31-probability-path-normalization-reference-resume-20261008-preparation-v1.json'
ADMITTED=HERE/'sft31-probability-path-normalization-reference-resume-20261008-admitted-plan-v2.json'


def normalized_row(values):
    maximum=max(values);weights=[math.exp(x-maximum) for x in values];denominator=math.fsum(weights)
    return maximum,denominator,[x/denominator for x in weights]


def admission(path):
    require(Path(path).resolve()==ADMITTED,'Exact prospective normalization CPU admission')
    prep,plan=read(PREP),read(path)
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False and plan['default_off'] is False
        and plan['dispatch_allowed'] is True and set(plan)-set(prep)=={'root_source_admission'},'Exact CPU root source admission')
    for key,value in prep.items():
        if key not in ('default_off','dispatch_allowed','source_sha256'):
            require(plan[key]==value,'Frozen prospective normalization field: '+key)
    require(all(plan['source_sha256'].get(k)==v for k,v in prep['source_sha256'].items()),'Frozen CPU source omitted/replaced')
    for name,digest in plan['source_sha256'].items():require(sha(name)==digest,'CPU source changed: '+name)
    review=plan['root_source_admission']
    require(set(review)=={'path','sha256'} and sha(review['path'])==review['sha256'],'Root CPU source review')
    binding=plan['retained_statistics_admission']
    require(sha(binding['path'])==binding['sha256'],'Original admitted statistics readout changed')
    admitted=read(binding['path'])
    require(admitted['schema']=='sft31_statistics_vs_gradient_score_readout_v1'
        and admitted['status']=='EXACT_PASSIVE_BASELINE_STATISTICS_GRADIENT_SCORES_COMPARED'
        and admitted['independent_baseline_reproduction']['passed'] is True
        and admitted['independent_all_allowed_proofs_finite'] is True
        and admitted['original_same_score_bridge_qualification_failed'] is True
        and admitted['statistics_vs_gradient_scores']['allowed_elements']==16769024
        and admitted['statistics_vs_gradient_scores']['raw_F32_bits_differ']==0
        and admitted['statistics_vs_gradient_scores']['RMS_difference']==0.,'Exact represented-score/passive baseline prerequisite')
    require(admitted['operation_admission']==plan['original_GPU_operation_binding'],'Exact originally source-admitted operation')
    operation=plan['original_GPU_operation_binding'];op=read(operation['admitted_plan']['path'])
    require(sha(operation['admitted_plan']['path'])==operation['admitted_plan']['sha256'],'Original GPU plan binding changed')
    runtime_pin=plan['retained_operation_runtime']
    require(sha(runtime_pin['path'])==runtime_pin['sha256'],'Original operation metadata changed');runtime=read(runtime_pin['path'])
    require(runtime['baseline_passed'] is True and runtime['all_allowed_proofs_finite'] is True
        and runtime['proof']==plan['retained_proof'] and runtime['hybrids_executed'] is False
        and runtime['original_same_score_bridge_qualification_failed'] is True,'Actual proof/scope baseline')
    require(admitted['original_statistics_score_loaded_bridge']==runtime['original_statistics_score_loaded_bridge']
        and admitted['original_gradient_score_loaded_bridge_failure_retained']==op['previous_failed_bridge'], 'Original bridge failures retained')
    for record in runtime['original_statistics_score_loaded_bridge']:
        require(record['all_outputs_exact'] is False and record['checks']['row_max_exact'] is True
            and all(record['checks'][key] is False for key in ('probability','gV_selected','gV_tile_partials','denominator_exact','centered_delta_exact')),
            'This diagnostic binds the existing failed bridge; no relabeling or hybrid assessment')
    return plan,runtime


def accumulator():return dict(count=0,absolute_sum=0.,square_sum=0.,maximum=0.,maximum_coordinate=None)


def record_errors(accumulator,actual,reference,coordinates):
    import numpy as np
    delta=np.asarray(actual,dtype=np.float64)-reference;absolute=np.abs(delta)
    require(bool(np.isfinite(delta).all()),'Finite conditional-reference errors')
    accumulator['count']+=int(delta.size);accumulator['absolute_sum']+=float(np.sum(absolute,dtype=np.float64))
    accumulator['square_sum']+=float(np.sum(delta*delta,dtype=np.float64))
    position=int(np.argmax(absolute));error=float(absolute.reshape(-1)[position])
    if error>accumulator['maximum']:
        accumulator['maximum']=error;accumulator['maximum_coordinate']={**coordinates(position),
            'reference':float(reference.reshape(-1)[position]),'actual':float(np.asarray(actual).reshape(-1)[position]),'actual_minus_reference':float(delta.reshape(-1)[position])}


def summary(accumulator):
    count=accumulator['count']
    return dict(elements=count,MAE=accumulator['absolute_sum']/count,RMS_error=math.sqrt(accumulator['square_sum']/count),
        maximum_absolute_error=accumulator['maximum'],maximum_coordinate=accumulator['maximum_coordinate'])


def analyze(plan,runtime):
    import numpy as np
    proof=runtime['proof'];path=Path(proof['path']);require(sha(path)==proof['sha256'],'Exact original proof payload')
    entries,base=header(path);header_contract(entries,base,path.stat().st_size,expected_shapes(True))
    results={arm:dict(maximum=accumulator(),denominator=accumulator(),probability=accumulator(),max_row_mass_error=0.,min_row_mass=2.,max_row_mass=0.) for arm in ('tc','statisticsScore')}
    fsum_checks=[];tokens=2047;keys=np.arange(tokens)
    for gang,heads in enumerate(((12,13,14,15),(8,9,10,11))):
        score=array(path,f'gang{gang}_statistics_scores_F32',('F32',[4,tokens,tokens]))
        maximums={arm:array(path,f'gang{gang}_'+('statisticsScore_' if arm!='tc' else '')+'row_max_F32',('F32',[4,tokens])) for arm in results}
        denominators={arm:array(path,f'gang{gang}_'+('statisticsScore_' if arm!='tc' else '')+'denominator_F32',('F32',[4,tokens])) for arm in results}
        probabilities={arm:array(path,arm+'_P_F32',('F32',[8,tokens,tokens])) for arm in results}
        for h,head in enumerate(heads):
            for first in range(0,tokens,32):
                last=min(first+32,tokens);rows=np.arange(first,last);allowed=keys[None,:]<=rows[:,None]
                scores=np.asarray(score[h,first:last],dtype=np.float64).copy();require(bool(np.isfinite(scores[allowed]).all()),'All original allowed score values finite')
                scores[~allowed]=-np.inf;maximum=np.max(scores,axis=-1);weights=np.exp(scores-maximum[:,None]);denominator=np.sum(weights,axis=-1,dtype=np.float64)
                reference=weights/denominator[:,None]
                for arm in results:
                    stats=results[arm];record_errors(stats['maximum'],maximums[arm][h,first:last],maximum,lambda i:dict(query_head=head,query=first+i))
                    record_errors(stats['denominator'],denominators[arm][h,first:last],denominator,lambda i:dict(query_head=head,query=first+i))
                    actual=np.asarray(probabilities[arm][head-8,first:last],dtype=np.float64)
                    require(bool(np.isfinite(actual).all()) and bool(np.all(actual>=0)) and bool(np.all(actual[~allowed]==0)),'Actual P finite/nonnegative/full causal support')
                    indices=np.flatnonzero(allowed);selected_actual=actual[allowed];selected_reference=reference[allowed]
                    def coordinate(index):
                        row,key=divmod(int(indices[index]),tokens);return dict(query_head=head,query=first+row,key=key)
                    record_errors(stats['probability'],selected_actual,selected_reference,coordinate)
                    mass=np.sum(actual,axis=-1,dtype=np.float64);stats['max_row_mass_error']=max(stats['max_row_mass_error'],float(np.max(np.abs(mass-1))))
                    stats['min_row_mass']=min(stats['min_row_mass'],float(np.min(mass)));stats['max_row_mass']=max(stats['max_row_mass'],float(np.max(mass)))
                for row in plan['reference_consistency_rows']:
                    if first<=row<last:
                        m,l,_=normalized_row([float(x) for x in score[h,row,:row+1]])
                        actual=float(denominator[row-first]);error=abs(actual-l)
                        require(m==float(maximum[row-first]) and error<=1e-12+1e-12*abs(l),'Predeclared F64 NumPy/math.fsum reference consistency')
                        fsum_checks.append(dict(query_head=head,query=row,F64_numpy_denominator=actual,math_fsum_denominator=l,absolute_difference=error))
        del score,maximums,denominators,probabilities
    return dict(arms={arm:dict(row_max=summary(stats['maximum']),denominator=summary(stats['denominator']),
        probability=summary(stats['probability']),maximum_abs_row_sum_minus1=stats['max_row_mass_error'],min_row_sum=stats['min_row_mass'],max_row_sum=stats['max_row_mass']) for arm,stats in results.items()},reference_consistency=fsum_checks)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0,"payload_reads":0}');return
    require(not args.output.exists() and len(os.sched_getaffinity(0))==1 and not os.environ.get('CUDA_VISIBLE_DEVICES')
        and os.environ.get('OPENBLAS_NUM_THREADS')=='1','Append-only CPU1/noGPU bounded environment')
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Original110s normalization CPU bound')));signal.setitimer(signal.ITIMER_REAL,110)
    plan,runtime=admission(args.plan);measurements=analyze(plan,runtime)
    result=dict(schema='sft31_conditional_score_F64_normalization_readout_v1',status='RETAINED_IDENTICAL_SCORE_CONDITIONAL_NORMALIZATION_ASSESSED',
        retained_statistics_admission=plan['retained_statistics_admission'],retained_proof_sha256=runtime['proof']['sha256'],measurements=measurements,
        heads=[8,9,10,11,12,13,14,15],tokens=2047,reference='Fresh F64 causal row max and exp-sum from the SAME actual represented F32 TC scores; no original M/L substitution.',
        original_failed_bridges_retained=True,original_QK_reference_errors_retained=plan['original_QK_reference_errors_retained'],
        original_strict_gQ_gK_gV_policy_unchanged=True,hybrids_executed=False,QK_GEMM_recomputations=0,
        complete_VJP_qualified=False,quality_qualified=False,performance_comparison=False,automatic_promotion=False,
        interpretation='Errors are conditional on represented TC scores. This does not remove QK score error versus represented-input FP64, prove a sole cause, isolate SFU accuracy from FP32 division/reduction, or qualify the original full backward.',
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)),seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_imports=0,GPU_calls=0,NumPy_used=True))
    require(result['CPU_resources']['seconds']<=110 and result['CPU_resources']['peak_RSS_bytes']<=2*2**30,'Original CPU resource/cost bound')
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(result['status'])


if __name__=='__main__':main()
