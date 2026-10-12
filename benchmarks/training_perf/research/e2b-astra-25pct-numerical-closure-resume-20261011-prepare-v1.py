"""Source/compact-metadata preparation only; no represented tensor reads."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from decimal import Context, Decimal

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='e2b-astra-25pct-numerical-closure-resume-20261011'
WORKER=HERE/(PREFIX+'-oracle-v1.py')
JOBS=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
INPUTS={
    'plan':HERE/'e2b-current-attention-precision-localization-resume-20261009-preparation-v3.json',
    'GPU':JOBS/'e2b_current_attention_head0_precision_localization_resume_20261009_gpu1_v1/worker/head0-precision-localization-result.json',
    'CPU':JOBS/'e2b_current_attention_head0_precision_localization_independent_CPU_resume_20261009_v3/worker/head0-precision-localization-independent-result.json',
}


def main():
    started=time.monotonic()
    os.sched_setaffinity(0,{43})
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s source stage')))
    signal.alarm(120)
    source={str(p):p.read_bytes() for p in [WORKER,Path(__file__),*INPUTS.values()]}
    assert sum(map(len,source.values()))<=32*2**20
    records={name:json.loads(source[str(path)]) for name,path in INPUTS.items()}
    old=records['plan']
    metrics=records['CPU']['stages'][0]['metrics']['gQ']
    assert records['CPU']['status']=='HEAD0_ROUNDING_SITE_DIAGNOSTIC_INDEPENDENTLY_REPRODUCED'
    assert metrics['coordinate_failures']==4 and metrics['each_row_failures']==0
    arrays=records['GPU']['retained_arrays']
    fp32=next(x for x in arrays if x['role']=='QK64_to_FP32_all_FP32-gQ-FP32')
    inputs=dict(fixture=old['current_fixture'],AV=old['forward_AV'],incoming=old['incoming_AV'],QK=old['QK_reference'],
                FP32gQ=fp32,nativegQ=old['native_outputs']['gQ'])
    plan=dict(schema='e2b_four_global_gQ_coordinates_oracle_PREP_v1',default_off=True,dispatch_allowed=False,
              worker=str(WORKER),inputs=inputs,closed_file_identities=None,root_source_review=None,
              coordinates=metrics['first32_strict_outliers'],source_sha256={p:hashlib.sha256(v).hexdigest() for p,v in source.items()},
              decision='Determine whether retained FP64 oracle uncertainty can explain all four strict near-zero global-head0 gQ failures; separate FP32 score rounding from downstream FP32 VJP error without changing acceptance gates.',
              policy=dict(original_BF16_ULP_multiplier=1.5,original_global_RMS_allowance=1e-6,
                          original_each_row_relative_RMSE=0.0045,original_exact_zero_row_budget=0,
                          interval_decimal_precision=80,max_oracle_width_fraction_of_original_coordinate_budget=0.001,
                          robust_failure_rule='min distance(retained BF16 diagnostic, truth interval) > unchanged original coordinate budget',
                          promotion=False),
              mathematical_contract='BF16 represented Q/shared K/shared V/incoming AV; scaling1, head0, global causal row prefix, T7437,D512. Exact integer dyadic QK/dP products and sums, outward-rounded80-digit softmax/Jacobian/selected gQ contraction. Controlled second oracle uses retained QK64 rounded exactly to binary32 and the same unrounded downstream mathematical contract. Retained production native BF16 and diagnostic FP32/BF16 values remain separate.',
              resources=dict(CPU_threads=1,RAM_MiB=512,worker_seconds=120,read_bytes_limit=32*2**20,retained_metadata_MiB=1,
                             GPU_calls=0,new_FP64_GPU_GEMMs=0,new_training_updates=0),
              limitations=['Selected global-head0 gQ only; does not close SM89 compact-local dQ, shared gK/gV, all-head, production candidate, training quality or MFU.',
                          'No full-file fixture hash reread: root must attest closed unchanged original provenance and bind dev/inode/size/mtime; worker validates layout and each read identity. Retained full-file SHA labels are provenance, not newly recomputed hashes.',
                          'Original failing labels remain. Oracle diagnostic cannot widen tolerances or automatically reclassify a candidate.',
                          'If120s or32MiB cap fails, retain failure; no automatic retry, new capture, full attention rerun or larger reference job.'])
    (HERE/(PREFIX+'-PREP-v1.json')).write_text(json.dumps(plan,indent=2)+'\n')
    spec=importlib.util.spec_from_file_location('_oracle',WORKER)
    module=importlib.util.module_from_spec(spec)
    exec(compile(source[str(WORKER)],str(WORKER),'exec'),module.__dict__)
    one,negative,zero=0x3f80,0xbf80,0
    interval,absolute=module.oracle([zero],[one],[[one],[negative]],[[one],[negative]],0)
    assert interval[0]<=1<=interval[1] and interval[1]-interval[0]<Decimal('1e-70')
    second,_=module.oracle([one],[one],[[one],[negative]],[[one],[negative]],0)
    ctx=Context(prec=160)
    w=ctx.exp(Decimal(2))
    expected=ctx.divide(ctx.multiply(Decimal(4),w),ctx.multiply(ctx.add(w,Decimal(1)),ctx.add(w,Decimal(1))))
    assert second[0]<=expected<=second[1]
    controlled,_=module.oracle([one],[one],[[one],[negative]],[[one],[negative]],0,[1.0,-1.0])
    assert controlled==second
    exact_zero=module.exact_dot([module.bf16(one),module.bf16(one)],[module.bf16(one),module.bf16(negative)])
    assert exact_zero==(Decimal(0),Decimal(0))
    try:module.bf16(0x7f80)
    except ValueError:pass
    else:raise AssertionError('Nonfinite BF16 accepted')
    saved=sys.argv
    try:
        sys.argv=[str(WORKER),'--run','--plan',str(HERE/(PREFIX+'-PREP-v1.json')),'--output',str(HERE/(PREFIX+'-must-not-exist'))]
        try:module.main()
        except ValueError:pass
        else:raise AssertionError('PREP dispatched')
    finally:sys.argv=saved
    assert not any(name in sys.modules for name in ('torch','numpy','safetensors','transformers'))
    proof=dict(status='SOURCE_SYNTHETIC_INTERVAL_AND_DEFAULT_OFF_PASS',source_and_compact_metadata_bytes=sum(map(len,source.values())),
               worker_sha256=hashlib.sha256(source[str(WORKER)]).hexdigest(),synthetic_checks=['equal-score exact derivative','nonzero-score160-digit closed form','controlled score32 oracle','exact dyadic cancellation','nonfinite input rejected','physical PREP dispatch rejected'],
               actual_fixture_payload_reads=0,GPU_calls=0,FP64_GPU_GEMMs=0,real_oracle_result=False,
               CPU=dict(seconds=time.monotonic()-started,affinity=sorted(os.sched_getaffinity(0)),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    (HERE/(PREFIX+'-source-proof-v1.json')).write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof))


if __name__=='__main__':main()
