"""Closed evidence only: native seam calibration or paired Q/KV/O differences."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='baseline32k-large-grpo-layer0-attention-seam-'
JOBS=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
NATIVE=JOBS/'baseline32k-large-grpo-native-layer0-attention-seam-v1'
LEARNER=JOBS/'baseline32k-large-grpo-learner-layer0-attention-seam-v1'
def require(value,message):
    if not value:raise ValueError(message)
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    path=Path(path)
    with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(path=str(path.resolve()),sha256=digest)
def closed(job):
    value=read(job/'receipt.json')
    require(value.get('exit_code') is not None,'Actual queue receipt must be closed before reading witnesses')
    return value
def fields(path,key):
    value=read(path)
    require(value['target_calls']==1 and len(value['observations'])==1 and not value['unknown']
        and value[key] is True,'Complete passive seam and original binding restored')
    result=value['observations'][0]['fields'];require(set(result)=={'Q','KV','O'},'All defined seam fields')
    for item in result.values():
        require(ref(item['path'])['sha256']==item['sha256'] and Path(item['path']).stat().st_size==item['bytes']
            and item['dtype']=='BF16' and item['byte_order']=='little','Actual retained byte witness identity')
    return value,result
def compare(a,b):
    import numpy as np
    require(a['shape']==b['shape'] and a['bytes']==b['bytes'],'Same represented field shape')
    actual=Path(a['path']).read_bytes();reference=Path(b['path']).read_bytes()
    sums=0.;denominator=0.;maximum=0.;exact=0;ulps={str(i):0 for i in range(5)};outliers=[]
    xbits=np.frombuffer(actual,dtype='<u2');ybits=np.frombuffer(reference,dtype='<u2')
    for start in range(0,len(xbits),65536):
        x=xbits[start:start+65536];y=ybits[start:start+65536]
        xf=(x.astype('<u4')<<16).view('<f4').astype('float64');yf=(y.astype('<u4')<<16).view('<f4').astype('float64')
        require(bool(np.isfinite(xf).all() and np.isfinite(yf).all()),'Finite retained BF16 field')
        error=np.abs(xf-yf);sums+=float(np.dot(error,error));denominator+=float(np.dot(yf,yf))
        maximum=max(maximum,float(error.max()));exact+=int(np.count_nonzero(x==y))
        xo=np.where(x&0x8000,0x8000-(x.astype('int32')&0x7fff),0x8000+x.astype('int32'))
        yo=np.where(y&0x8000,0x8000-(y.astype('int32')&0x7fff),0x8000+y.astype('int32'))
        distance=np.abs(xo-yo)
        for boundary in range(5):ulps[str(boundary)]+=int(np.count_nonzero(distance<=boundary))
        largest=np.argpartition(error,-min(8,len(error)))[-min(8,len(error)):]
        for index in largest:
            outliers.append(dict(flat_index=start+int(index),native=float(xf[index]),learner=float(yf[index]),
                abs_error=float(error[index]),BF16_lattice_steps=int(distance[index])))
        outliers.sort(key=lambda row:row['abs_error'],reverse=True);outliers=outliers[:8]
    return dict(elements=len(actual)//2,shape=a['shape'],native_and_learner_exact=exact,
        relative_L2_against_learner=math.sqrt(sums/denominator) if denominator else None,
        max_abs_error=maximum,elements_with_lattice_distance_at_most=ulps,
        largest_absolute_differences=outliers,native=ref(a['path']),learner=ref(b['path']),
        mathematical_equivalence_or_q_causality_qualified=False)
def native_readout():
    receipt=closed(NATIVE);require(receipt['exit_code']==0 and not receipt['timed_out'],'Native arm successfully closed')
    calibration=read(NATIVE/'worker/native-attention-seam-calibration.json')
    base=calibration['native_BODY5_q_sampler_hidden_cache_calibration']
    require(calibration['complete_passive_seam'] and calibration['current_KV_matches_original_witness']
        and base['layer_attribution_admitted'],'Original native calibration prerequisite')
    observation,items=fields(NATIVE/'worker/native-layer0-attention-seam.json','original_impl_method_restored')
    row=observation['observations'][0];require(row['layout']['logical_pages']==list(range(36,101))
        and row['layout']['mathematical_head_dim']==256 and row['layout']['physical_last_dim']==512
        and row['layout']['attended_positions']==1024 and row['layout']['physical_tail_values_copied']==0,
        'Actual mathematical window/head size; no padding or physical-width credit')
    return dict(native_receipt=ref(NATIVE/'receipt.json'),native_calibration=ref(NATIVE/'worker/native-attention-seam-calibration.json'),
        native_original_control_reproduced=True,fields=items,prediction_position=1609,
        attended_key_positions=[586,1610],native_live_query_rows=394,
        physical_page_mapping=row['layout'],native_padding_rows=row['padded_query_rows'],
        original_kernel_return_preserved=True,paired_learner_pending=True)
def paired_readout():
    result=native_readout();receipt=closed(LEARNER)
    require(not receipt['timed_out'],'Learner observer has natural closure; no timeout attribution')
    reports=[read(LEARNER/f'worker/rank{rank}.learner-first-layer-calibration.json') for rank in range(6)]
    require(all(report['learner_observer_calibrated'] and report['original_control6_q_reproduced']
        and report['final_hidden_matches_original'] for report in reports),
        'All six original learner q/finalhidden controls must reproduce before correspondence')
    observation,items=fields(LEARNER/'worker/rank1.learner-layer0-attention-seam.json','original_backend_restored')
    row=observation['observations'][0]
    require(row['full_row_tokens']==1646 and row['logical_key_positions']==[586,1610]
        and row['physical_padding_or_masked_future_rows_copied']==0,'Original full learner row retained; only same attended fields')
    parity=[read(LEARNER/f'worker/rank{rank}.parity.json') for rank in range(6)]
    rejected=[rank for rank,item in enumerate(parity) if item['local_selected_call_parity_passed'] is False]
    result.update(paired_learner_pending=False,learner_receipt=ref(LEARNER/'receipt.json'),
        learner_queue_exit=receipt['exit_code'],learner_original_controls_reproduced=True,
        original_q_rejected_ranks=rejected,learner_q_rejection_preserved=bool(rejected),learner_full_row_tokens=1646,
        native394_vs_learner1646_projection_shape_distinction=True,
        comparison={name:compare(result['fields'][name],items[name]) for name in ('Q','KV','O')})
    result.pop('fields')
    return result
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',choices=('native','paired'));args=parser.parse_args()
    if args.closed is None:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'Bounded CPU45 closed-readout only')
        signal.alarm(60);start=time.monotonic()
        result=native_readout() if args.closed=='native' else paired_readout()
        result.update(scope='Passive retained original attention operands; no arithmetic candidate or causal whole-score proof.',
            checked_at_UTC=datetime.now(timezone.utc).isoformat(),CPU_affinity=[45],GPU_framework_calls=0,
            actual_CPU_seconds=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            readout_source=ref(__file__),backward_steps=0,optimizer_steps=0,new_rollouts=0,MFU=None,
            numerical_qualified=False,training_quality_qualified=False)
        require(result['peak_RSS_bytes']<=512*2**20,'Closed-readout≤512MiB measured RSS')
        path=HERE/(PREFIX+args.closed+'-readout-v1.json')
        with path.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
        print(json.dumps(dict(readout=ref(path))))
