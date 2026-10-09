"""Default-off independent original13187 windowed-F64 memory/lifecycle readout."""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
import e2b_query_tiled_fullmodel_memory_readout_resume_20261008 as original
import e2b_query_tiled_windowed_fp64_fullmodel_memory_resume_20261008 as worker

HERE=Path(__file__).resolve().parent;ROOT=original.ROOT
STEM='e2b-query-tiled-windowed-fp64-fullmodel-memory-resume-20261008-'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_windowed_fp64_actual13187_fullmodel_memory_resume_20261008_gpu0_v2'
ORIGINAL_SHA='cc8bbbb9476c8792429b37c5a1782b10bf1871008a5aa6171c554af810275f37'
require,sha,read=original.require,original.sha,original.read


def window_ledger(row):
    tokens,window,dim=13187,row['sliding_window'],row['head_dim']
    ranges=[[s,min(s+512,tokens),max(0,s-511) if window else 0,min(s+512,tokens) if window else tokens]
            for s in range(0,tokens,512)]
    require(row['tile_query_and_key_ranges']==ranges and row['supplied_mask_sliced_not_replaced'] is True
        and row['global_full_key_set_unchanged'] is (window is None),'Actual query512/window512/full-global ranges')
    mask=row['mask_witness'];domain=row['zero_weight_domain']
    require(mask['full_canonical_mask_verified'] is True and type(mask['mask_identity_cache_hit']) is bool
        and mask['new_mask_elements_checked']==(0 if mask['mask_identity_cache_hit'] else tokens*tokens)
        and type(mask['mask_tensor_version']) is int and mask['mask_tensor_version']>=0,
        'Executed complete supplied-mask identity/version witness')
    require(all(math.isfinite(domain[key]) and 0<=domain[key]<=65536 for key in ('Q_abs_max','K_abs_max'))
        and domain['V_finite'] is True and domain['declared_QK_abs_max']==65536.
        and domain['conservative_F64_score_abs_bound']==2*dim*65536.**2
        and domain['mask_minimum']==-3.3895313892515355e38
        and domain['masked_minus_rowmax_upper_bound']==-3.3895313892515355e38+4*dim*65536.**2
        and domain['F64_exp_exact_zero_below']==-800.
        and domain['removed_probabilities_exact_zero_under_declared_domain'] is True,
        'Source-bound runtime finite/domain/zero-weight witness; no raw QKV payload retained')


def source():
    require(sha(original.__file__)==ORIGINAL_SHA,'Original independently-qualified memory reader changed')
    raw=Path(original.__file__).read_text()
    node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='assess')
    code=ast.get_source_segment(raw,node)
    for before,after in [
        ("'preparation-v1.json'","'preparation-v2.json'"),
        ("'worker/fullmodel-memory-screen.json'","'worker/windowed-fp64-fullmodel-memory-screen.json'"),
        ("receipt['wall_seconds'] <= 120","receipt['wall_seconds'] <= 180"),
        ("manifest['timeout_seconds'] == 120","manifest['timeout_seconds'] == 180"),
        ("result['worker_seconds'] <= 110","result['worker_seconds'] <= 170"),
        ("'e2b_query_tiled_fullmodel_retained13187_memory_screen_v1'","'e2b_windowed_fp64_fullmodel_retained13187_memory_screen_v1'"),
        ("'ACTUAL_13187_QUERY_TILED_POLICY_FORWARD_AND_UNIT_VJP_MEMORY_SCREEN_COMPLETED'","'ACTUAL_13187_WINDOWED_F64_POLICY_FORWARD_AND_UNIT_VJP_MEMORY_SCREEN_COMPLETED'"),
        ("'F32_shared_casts_outside_tiles'","'F64_shared_casts_outside_tiles'"),
        ("'root_actual13187_query_tiled_fullmodel_memory_readout_v1'","'root_actual13187_windowed_fp64_fullmodel_memory_readout_v1'"),
        ("'ACTUAL_13187_QUERY_TILED_FULLMODEL_UNIT_VJP_MEMORY_SCREEN_VERIFIED'","'ACTUAL_13187_WINDOWED_F64_FULLMODEL_UNIT_VJP_MEMORY_SCREEN_VERIFIED'")]:
        code=worker.operation.replace(code,before,after)
    code=worker.operation.replace(code,
        "    unqualified = ('probabilities_exported'", "        window_ledger(row)\n    worker.qualification(plan)\n    require(result['qualified_generated_operation']==plan['qualified_operation'], 'Executed new operation qualification binding')\n    unqualified = ('probabilities_exported'")
    return code


def assess():
    scope={**vars(original),'__file__':__file__,'STEM':STEM,'JOB':JOB,
           'window_ledger':window_ledger,'worker':worker}
    exec(compile(source(),__file__+':original-closed-memory-assessment','exec'),scope)
    return scope['assess']()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true')
    p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"dispatch_admitted":false,"GPU_framework_calls":0}');return
    require(a.plan and a.output and not a.output.exists(),'Fresh explicit CPU plan/output required')
    plan=read(a.plan)
    require(plan['dispatch_admitted'] is True and plan['default_off'] is False
        and plan['reader_sha256']==sha(__file__) and len(os.sched_getaffinity(0))==1,
        'Exact oneCPU independent reader admission')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in
        ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'NoCUDA/single math thread')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Pinned prospective source')
    expected={'preparation':HERE/(STEM+'preparation-v2.json'),'admitted_plan':HERE/(STEM+'admitted-plan-v2.json'),
        'manifest':HERE/(STEM+'manifest-v2.json')}
    require(plan['operation']['job']==str(JOB),'Original prospective job route')
    for key,path in expected.items():
        require(plan['operation'][key]=={'path':str(path),'sha256':sha(path)},'Actual packet binding '+key)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Memory CPU readout110s')))
    signal.setitimer(signal.ITIMER_REAL,110);began=time.monotonic();result=assess()
    require('torch' not in sys.modules,'No framework import')
    result['CPU_affinity']=sorted(os.sched_getaffinity(0))
    result['CPU_seconds']=time.monotonic()-began
    result['peak_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    require(result['CPU_seconds']<=110 and result['peak_RSS_bytes']<=2*2**30,'Bounded CPU readout')
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    signal.setitimer(signal.ITIMER_REAL,0)

if __name__=='__main__':main()
