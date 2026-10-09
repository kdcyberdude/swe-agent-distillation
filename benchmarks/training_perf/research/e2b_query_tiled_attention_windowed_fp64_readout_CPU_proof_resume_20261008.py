"""Synthetic complete-case reader boundaries; no Torch, actual GPU output, or contractions."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import tempfile
import time
import numpy as np
import e2b_query_tiled_attention_windowed_fp64_readout_resume_20261008 as r
from sft31_sdpa_fp64_reference_v1 import rounding


def run():
    began=time.monotonic();checks=[]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('F64 reader proof110s')));signal.setitimer(signal.ITIMER_REAL,110)
    assert len(os.sched_getaffinity(0))==1 and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    def check(name,ok):assert ok,name;checks.append({'name':name,'passed':True})
    def reject(name,fn):
        try:fn()
        except (ValueError,KeyError):check(name,True)
        else:check(name,False)
    for case in [['tiny-local',3,256,512],['tiny-global',5,512,None]]:
        name,tokens,dim,window=case
        expected={'input.Q':(1,8,tokens,dim),'input.K':(1,1,tokens,dim),'input.V':(1,1,tokens,dim),
            'input.gY':(1,tokens,8,dim),'input.mask':(1,1,tokens,tokens)}
        rows=np.arange(tokens)[:,None];cols=np.arange(tokens)[None,:];allowed=cols<=rows
        if window is not None:allowed&=(rows-cols)<window
        mask=np.where(allowed,0,0xff7f).astype('<u2')[None,None]
        original={k:np.zeros(shape,dtype='<u2') for k,shape in expected.items()};original['input.mask']=mask
        for key,shape in [('Y',(1,tokens,8,dim)),('gQ',(1,8,tokens,dim)),('gK',(1,1,tokens,dim)),('gV',(1,1,tokens,dim))]:
            high=np.full(shape,.125,dtype='<f8');original['reference64.'+key]=high
        data={k:arr.copy() for k,arr in original.items() if k.startswith('input.')}
        for arm in r.worker.ARMS:
            for key in ('Y','gQ','gK','gV'):data[arm+'.'+key]=rounding(original['reference64.'+key])[1]
        oldstage={'seed':731800,'proof':{'path':'synthetic-original-only','sha256':'a'*64}}
        call={'Q_shape':[1,8,tokens,dim],'K_shape':[1,1,tokens,dim],'V_shape':[1,1,tokens,dim],
            'mask_shape':[1,1,tokens,tokens],'mask_dtype':'torch.bfloat16','head_dim':dim,'GQA_groups':8,
            'scale':1.,'dropout':0.,'sliding_window':window,'query_tile':512,'planned_query_tiles':math.ceil(tokens/512),
            'F64_shared_casts_outside_tiles':True,'probability_exported':False,'nested_nonreentrant_tile_checkpoint':True}
        call.update({'tile_query_and_key_ranges':[[0,tokens,0,tokens]],
            'supplied_mask_sliced_not_replaced':True,'global_full_key_set_unchanged':window is None,
            'mask_witness':{'full_canonical_mask_verified':True,'mask_identity_cache_hit':False,
                'new_mask_elements_checked':tokens*tokens,'mask_tensor_version':0},
            'zero_weight_domain':{'Q_abs_max':0.,'K_abs_max':0.,'V_finite':True,
                'declared_QK_abs_max':65536.,'conservative_F64_score_abs_bound':2*dim*65536.**2,
                'mask_minimum':-3.3895313892515355e38,
                'masked_minus_rowmax_upper_bound':-3.3895313892515355e38+4*dim*65536.**2,
                'F64_exp_exact_zero_below':-800.,'removed_probabilities_exact_zero_under_declared_domain':True}})
        stage={'case':name,'tokens':tokens,'head_dim':dim,'window':window,'seed':oldstage['seed'],
            'original_represented_proof':oldstage['proof'],'generated_inputs_not_model_capture':True,
            'same_represented_inputs_and_incoming_all_arms':True,
            'reference_arithmetic':'Reuse pinned original full-row F64 reference; no new full-reference contraction',
            'tensors':{k:{'dtype':'BF16','shape':list(a.shape)} for k,a in data.items()},
            'arm_call_ledgers':{arm:[copy.deepcopy(call)] for arm in r.worker.ARMS}}
        result=r.case_metrics(stage,oldstage,data,original,case)
        check(name+' full inputs Y/Q/K/V and each arm strict accuracy accepted',result['all_candidate_original_accuracy_gates_pass']
              and all(result['represented_fixture_full_bytes_unchanged'].values()) and len(result['metrics'])==8)
        changed={k:a.copy() for k,a in data.items()};changed['windowed_fp64_candidate_repeat.Y'].ravel()[0]+=1
        result=r.case_metrics(stage,oldstage,changed,original,case)
        check(name+' repeatability separate from strict accuracy',result['all_candidate_original_accuracy_gates_pass']
              and result['candidate_repeat_full_bytes_exact_diagnostic']['Y'] is False)
        changed={k:a.copy() for k,a in data.items()};changed['windowed_fp64_candidate.gQ'][0,0,0]=0
        result=r.case_metrics(stage,oldstage,changed,original,case)
        check(name+' full gradient coordinate/row failure retained',not result['all_candidate_original_accuracy_gates_pass']
              and result['metrics']['windowed_fp64_candidate.gQ']['coordinate_failures']==dim
              and result['metrics']['windowed_fp64_candidate.gQ']['each_row_failures']==1)
        for key in expected:
            changed={k:a.copy() for k,a in data.items()};changed[key].ravel()[0]^=1
            reject(name+' changed represented '+key,lambda changed=changed:r.case_metrics(stage,oldstage,changed,original,case))
        changed=data.copy();changed.pop('windowed_fp64_candidate_repeat.gV')
        reject(name+' missing complete repeat gradient',lambda:r.case_metrics(stage,oldstage,changed,original,case))
        changed=copy.deepcopy(stage);changed['tensors']['windowed_fp64_candidate.gK']['dtype']='F64'
        reject(name+' changed gradient dtype',lambda:r.case_metrics(changed,oldstage,data,original,case))
        changed=copy.deepcopy(stage);changed['original_represented_proof']['sha256']='b'*64
        reject(name+' old reference source changed',lambda:r.case_metrics(changed,oldstage,data,original,case))
        for key,value in [('F64_shared_casts_outside_tiles',False),('query_tile',256),('planned_query_tiles',2),
            ('nested_nonreentrant_tile_checkpoint',False),('probability_exported',True),('scale',.5),('sliding_window',7)]:
            changed=copy.deepcopy(stage);changed['arm_call_ledgers']['windowed_fp64_candidate'][0][key]=value
            reject(name+' changed actual '+key,lambda changed=changed:r.case_metrics(changed,oldstage,data,original,case))
        bad=data.copy();bad['windowed_fp64_candidate.Y']=bad['windowed_fp64_candidate.Y'].copy();bad['windowed_fp64_candidate.Y'].ravel()[0]=0x7f80
        reject(name+' nonfinite result',lambda:r.case_metrics(stage,oldstage,bad,original,case))
        for path,value in [
            (('tile_query_and_key_ranges',),[[0,tokens,0,tokens-1]]),
            (('supplied_mask_sliced_not_replaced',),False),
            (('mask_witness','full_canonical_mask_verified'),False),
            (('mask_witness','new_mask_elements_checked'),0),
            (('zero_weight_domain','Q_abs_max'),1.),
            (('zero_weight_domain','declared_QK_abs_max'),131072.),
            (('zero_weight_domain','V_finite'),False),
            (('zero_weight_domain','F64_exp_exact_zero_below'),-700.),
            (('zero_weight_domain','removed_probabilities_exact_zero_under_declared_domain'),False)]:
            changed=copy.deepcopy(stage);target=changed['arm_call_ledgers']['windowed_fp64_candidate'][0]
            for key in path[:-1]:target=target[key]
            target[path[-1]]=value
            reject(name+' changed crop/exactzero witness '+'.'.join(path),
                lambda changed=changed:r.case_metrics(changed,oldstage,data,original,case))
    check('CPU-only reader imports no Torch and performs no framework/GPU contraction','torch' not in sys.modules)
    result={'schema':'e2b_query_tiled_attention_windowed_fp64_complete_case_CPU_proof_v1','status':'PASS','checks':checks,'checks_count':len(checks),
        'reader_sha256':r.sha(r.__file__),'worker_sha256':r.sha(r.worker.__file__),'proof_source_sha256':r.sha(__file__),
        'CPU':{'wall_seconds':time.monotonic()-began,'affinity':sorted(os.sched_getaffinity(0)),
            'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_framework_calls':0,'math_threads':1},
        'scope':'Synthetic all-array case boundary proof only, independent accuracy/repeat gates and negative fixture/geometry/source/casting/checkpoint/dtype/coverage guards. No real retained GPU candidate outputs read.'}
    assert result['CPU']['wall_seconds']<110 and result['CPU']['peak_RSS_bytes']<2*2**30
    signal.setitimer(signal.ITIMER_REAL,0);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();result=run()
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':result['status'],'checks':result['checks_count'],'CPU':result['CPU']}))
