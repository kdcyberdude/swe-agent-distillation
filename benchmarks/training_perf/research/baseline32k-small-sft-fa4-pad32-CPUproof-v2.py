"""Reuse the original padding proof; verify only the smaller actual cache cap."""
import copy
import json
import os
import sys
from pathlib import Path
from types import FunctionType

worker=__import__('baseline32k-small-sft-fa4-pad32-worker-v2')
controller=__import__('baseline32k-small-sft-fa4-pad32-controller-v2')
builder=__import__('baseline32k-small-sft-fa4-pad32-PREP-build-v2')
original=__import__('baseline32k-small-sft-fa4-pad32-CPUproof-v1')
observer=worker.base.base.observer


def prove():
    edits=[
        ("worker.run.__code__ is worker.base.run.__code__ and controller.main.__code__ is controller.base.main.__code__",
         "worker.run.__code__ is worker.base.run.__code__ and controller.main.sft600_source_inverse_verified",1),
        ('operation.base.configure','operation.base.base.configure',3),
    ]
    inherited=observer.private(original.prove,None,edits,globals_override=dict(
        worker=worker,controller=controller,builder=builder,__file__=__file__))
    result=inherited()
    changes=[(before,after) for before,after in zip(controller.base.edits,controller.edits) if before!=after]
    if len(changes)!=1:raise AssertionError('Only one actual compiler cache gate may change')
    old,new=changes[0]
    expected=old[1].replace('<=3*2**30','<=2*2**30').replace('compiler cache3GiB cap','compiler cache2GiB cap')
    if new!=(old[0],expected,old[2]):raise AssertionError('Exact actual2GiB sampled cache gate')
    if not (controller.CACHE_BYTES==worker.operation.LIMITS['compiler_cache_bytes']==2*2**30):
        raise AssertionError('Actual smaller compiler cache bound joins metadata')
    if controller.main.__globals__['worker'] is not worker:raise AssertionError('Actual new worker namespace')
    for name in ('run','main','admission','queue_sources','identity_gate'):
        if getattr(worker,name).__code__ is not getattr(worker.base,name).__code__:
            raise AssertionError('Unchanged original worker code '+name)
    prep=builder.build()
    if prep['cost']!=worker.operation.LIMITS or prep['compiler_cache_reserve_bytes']!=2*2**30:
        raise AssertionError('Preparation resource join')
    for key in ('policy','padding','execution','reserved_gpus','active_compute_physical_gpu','timeout_seconds'):
        if prep[key]!=worker.read(worker.base.PREP)[key]:raise AssertionError('Original contract '+key)
    result['checks']+=['Only actual sampled compiler cache gate changed3GiB to2GiB',
        'Unchanged complete worker bodies and v2 exact public namespace',
        'Original padding/math/references/tolerances/resources unchanged',
        'PREP reserve matches actual controller cap; all lower budgets identical']
    result['schema']='current32K_local_FA4_future_pad32_CPUproof_v2'
    result['source_sha256']=builder.sources()
    result['cache_cap_bytes']=2*2**30
    return result


if __name__=='__main__':
    proof=prove();worker.write(builder.PROOF,proof);prep=builder.build()
    prep['source_proof'][str(builder.PROOF)]=worker.sha(builder.PROOF);worker.write(worker.PREP,prep)
    print(json.dumps(dict(passed=True,checks=len(proof['checks']),seconds=proof['seconds'],
        PREP_sha256=worker.sha(worker.PREP),proof_sha256=worker.sha(builder.PROOF),source_pins=len(prep['source_sha256']))))
