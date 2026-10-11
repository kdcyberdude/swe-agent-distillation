"""Four FP32 same-position attention references; no model/GPU/policy update."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='baseline32k-large-grpo-layer0-attention-seam-'
PLAN=dict(scope='Own-input operation references and input substitutions; no actual body/policy counterfactual or gradient qualification.',
    CPU_affinity=[45],maximum_seconds=60,maximum_RSS_bytes=2**30,context_cap=32768,
    original_learner_row_tokens=1646,native_cached_query_rows=394,prediction_position=1609,
    attended_positions=[586,1610],query_heads=32,KV_heads=16,head_dim=256,GQA_group_size=2,
    scale=1.,softcap=None,dropout=0.,reference_arithmetic='CPU FP32 dot, stable max-subtracted FP32 exp/sum, FP32 weighted V.',
    conditions=['nativeQ_nativeKV','learnerQ_learnerKV','nativeQ_learnerKV','learnerQ_nativeKV'],
    BF16_rounding_unit=2**-8,FP32_rounding_unit=2**-24,
    comparison='Observed BF16 O versus own-input FP32 reference; substitutions only between retained same-position operands.',
    predeclared_outlier_scope='Conditional ordinary FP32 QK/softmax, BF16 probability/output rounding envelope; reference implementation screening only, never full learner qualification.',
    outlier_envelope_formula='[expm1(2*gamma256*max_j(sum_d(abs(qd*kjd))))+2*uBF16+uBF16^2+gamma1024]*sum_j(pj*abs(vjd))+2^-126',
    extra_centering_or_different_kernel_reduction_rounding_not_certified=True,
    model_or_weights_loaded=False,GPU_calls=0,FP64_GPU_used=False,FP64_model_buffers=False,
    backward_steps=0,optimizer_steps=0,new_rollouts=0,numerical_qualified=False,training_quality_qualified=False)
def require(value,message):
    if not value:raise ValueError(message)
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    with Path(path).open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(path=str(Path(path).resolve()),sha256=digest)
def peak():
    fields=dict(line.split(':',1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
    return int(fields['VmHWM'].split()[0])*1024
def rne_BF16(np,values):
    bits=np.asarray(values,dtype='<f4').view('<u4');upper=((bits+0x7fff+((bits>>16)&1))>>16).astype('<u2')
    return upper,(upper.astype('<u4')<<16).view('<f4')
def original(np,path,shape):
    value=np.frombuffer(Path(path).read_bytes(),dtype='<u2')
    require(value.size==math.prod(shape),'Exact represented BF16 field count')
    return (value.astype('<u4')<<16).view('<f4').reshape(shape)
def reference(np,Q,KV):
    result=np.empty((32,256),dtype='float32');bounds=np.empty_like(result);entropies=[]
    unit=np.float32(2**-8);gamma_D=np.float32(256*2**-24/(1-256*2**-24));gamma_N=np.float32(1024*2**-24/(1-1024*2**-24))
    for head in range(32):
        K=KV[head//2,:,:256];V=KV[head//2,:,256:];q=Q[head]
        logits=K@q;logits-=logits.max();p=np.exp(logits,dtype=np.float32);p/=p.sum(dtype=np.float32)
        result[head]=p@V
        logit_bound=gamma_D*(np.abs(K)@np.abs(q)).max()
        factor=np.expm1(np.float32(2)*logit_bound)+np.float32(2)*unit+unit*unit+gamma_N
        bounds[head]=factor*(p@np.abs(V))+np.float32(2**-126)
        entropies.append(float(-(p*np.log(np.maximum(p,np.float32(2**-126)))).sum(dtype=np.float32)))
    require(np.isfinite(result).all() and np.isfinite(bounds).all(),'Finite FP32 reference and declared conditional envelope')
    return result,bounds,entropies
def summary(np,actual,reference,bounds):
    errors=np.abs(actual-reference);quantized,rounded=rne_BF16(np,reference)
    actual_bits=actual.astype('<f4').view('<u4')>>16
    ordered=lambda bits:np.where(bits&0x8000,0x8000-(bits.astype('int32')&0x7fff),0x8000+bits.astype('int32'))
    lattice=np.abs(ordered(actual_bits)-ordered(quantized))
    indices=np.argpartition(errors.reshape(-1),-8)[-8:];indices=indices[np.argsort(-errors.reshape(-1)[indices])]
    return dict(relative_L2=float(np.linalg.norm((actual-reference).astype('float64'))/np.linalg.norm(reference.astype('float64'))),
        max_abs=float(errors.max()),p50_abs=float(np.median(errors)),p90_abs=float(np.quantile(errors,.9)),
        exact_to_rounded_reference=int(np.count_nonzero(actual==rounded)),elements=8192,
        BF16_lattice_distance_at_most={str(n):int(np.count_nonzero(lattice<=n)) for n in range(5)},
        conditional_envelope_outliers=int(np.count_nonzero(errors>bounds)),
        largest_absolute_differences=[dict(head=int(i)//256,dimension=int(i)%256,actual=float(actual.reshape(-1)[i]),
            FP32_reference=float(reference.reshape(-1)[i]),abs_error=float(errors.reshape(-1)[i]),
            declared_conditional_envelope=float(bounds.reshape(-1)[i]),BF16_lattice_steps=int(lattice.reshape(-1)[i])) for i in indices])
def execute():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45/no GPU visibility')
    signal.alarm(60);start=time.monotonic()
    plan_path=HERE/(PREFIX+'CPU-reference-plan-v1.json')
    with plan_path.open('x') as stream:json.dump(PLAN,stream,indent=2);stream.write('\n')
    pair_path=HERE/(PREFIX+'paired-readout-v3.json');pair=read(pair_path)
    require(pair['native_original_control_reproduced'] and pair['learner_original_controls_reproduced']
        and pair['learner_full_row_tokens']==1646,'Actual both original body/control reproductions required')
    import numpy as np
    fields={}
    for side in ('native','learner'):
        fields[side]={}
        for name,shape in (('Q',(32,256)),('KV',(16,1024,512)),('O',(32,256))):
            descriptor=pair['comparison'][name][side];require(ref(descriptor['path'])==descriptor,'Retained same represented byte field')
            fields[side][name]=original(np,descriptor['path'],shape)
    conditions={};values={}
    for q,kv in (('native','native'),('learner','learner'),('native','learner'),('learner','native')):
        name=q+'Q_'+kv+'KV';value,bound,entropy=reference(np,fields[q]['Q'],fields[kv]['KV']);values[name]=value
        path=HERE/(PREFIX+'CPU-reference-'+name+'-v1.FP32.bin');data=value.astype('<f4').tobytes()
        with path.open('xb') as stream:stream.write(data)
        conditions[name]=dict(reference=ref(path),shape=[32,256],dtype='FP32',bytes=len(data),entropy_by_head=entropy,
            matching_native_O=summary(np,fields['native']['O'],value,bound),
            matching_learner_O=summary(np,fields['learner']['O'],value,bound),
            own_input_reference=q==kv,input_substitution_is_not_actual_model_or_policy_replay=q!=kv)
    baseline=values['nativeQ_nativeKV'];denominator=float(np.linalg.norm(baseline.astype('float64')))
    substitutions={key:dict(relative_L2_to_native_own_reference=float(np.linalg.norm((value-baseline).astype('float64'))/denominator),
        max_abs_to_native_own_reference=float(np.abs(value-baseline).max())) for key,value in values.items()}
    result=dict(checked_at_UTC=datetime.now(timezone.utc).isoformat(),plan=ref(plan_path),source=ref(__file__),
        paired_evidence=ref(pair_path),actual_seconds=time.monotonic()-start,peak_RSS_bytes=peak(),
        conditions=conditions,input_substitution_changes=substitutions,
        actual_operation_reference_only=True,FP64_only_for_CPU_error_statistics=True,
        no_original_learner_q_rejection_relaxed=True,backward_steps=0,optimizer_steps=0,
        full_model_or_gradient_or_quality_or_causal_q_qualification=False)
    require(result['peak_RSS_bytes']<=2**30,'CPU≤1GiB process high-water')
    path=HERE/(PREFIX+'CPU-reference-readout-v1.json')
    with path.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    return dict(readout=ref(path),seconds=result['actual_seconds'],peak_RSS_bytes=result['peak_RSS_bytes'])
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    print(json.dumps(execute() if args.execute else dict(default_off=True,GPU_calls=0)))
