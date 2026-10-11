"""Only new masked-case/source-route proof; frozen numerical math proof reused."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-fused-op-'
def load(suffix,name):
    spec=importlib.util.spec_from_file_location(name,HERE/(PREFIX+suffix))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def main():
    began=time.monotonic();worker=load('numerical-worker-v2.py','retry_proof_worker')
    controller=load('numerical-controller-v2.py','retry_proof_controller')
    builder=load('numerical-PREP-build-v3.py','retry_proof_builder');plan=builder.build(include_proof=False)
    checks=0;mutations=0
    def check(ok):
        nonlocal checks
        if not ok:raise AssertionError('Actual masked retry source/interface contract')
        checks+=1
    def reject(call):
        nonlocal mutations
        try:call()
        except ValueError:mutations+=1;return
        raise AssertionError('Invalid masked/general case accepted')
    admitted=dict(plan,default_off=False,dispatch_allowed=True,
        root_admission=dict(review={},attempt_id='0'*32,admitted=True))
    check(worker.validate_plan(plan,admitted) is admitted)
    check(worker.run.source_inverse_verified and controller.main.source_inverse_verified)
    check(worker.operation.__file__==worker.old.operation.__file__ and worker.operation.POLICY==worker.old.operation.POLICY)
    check(worker.admission.__globals__['AP']==worker.AP and worker.main.__globals__['run'] is worker.run
        and controller.main.__globals__['WORKER']==worker.ENTRY)
    def stats(nonzero):
        return dict(q=dict(nonzero=True,norm_FP32=1),incoming=dict(nonzero=nonzero,norm_FP32=int(nonzero)),
            ds_high=dict(nonzero=nonzero,norm_FP32=int(nonzero)),ds_low=dict(nonzero=False,norm_FP32=0))
    full,tail=[next(r for r in plan['fixture_records'] if r['label']==n) for n in ('full256','tail')]
    check(worker.classify_case(full,stats(False),plan)=='masked_zero_gradient_regression')
    check(worker.classify_case(tail,stats(True),plan)=='nonzero_general_gradient')
    reject(lambda:worker.classify_case(full,stats(True),plan));reject(lambda:worker.classify_case(tail,stats(False),plan))
    changed=stats(True);changed['ds_high']=dict(nonzero=False,norm_FP32=0)
    reject(lambda:worker.classify_case(tail,changed,plan))
    changed=stats(False);changed['q']=dict(nonzero=False,norm_FP32=0)
    reject(lambda:worker.classify_case(full,changed,plan))
    check(controller.completed_case(dict(label='full256',case_role=worker.ROLES['full256'],incoming_norm_FP32=0),plan))
    check(controller.completed_case(dict(label='tail',case_role=worker.ROLES['tail'],incoming_norm_FP32=1),plan))
    check(not controller.completed_case(dict(label='tail',case_role=worker.ROLES['tail'],incoming_norm_FP32=0),plan))
    check(not controller.completed_case(dict(label='full256',case_role=worker.ROLES['tail'],incoming_norm_FP32=0),plan))
    for label in ('full256','tail'):
        p=copy.deepcopy(plan);p['case_roles'][label]='wrong'
        a=dict(p,default_off=False,dispatch_allowed=True,root_admission=admitted['root_admission'])
        reject(lambda p=p,a=a:worker.validate_plan(p,a))
    for suffix in ('numerical-worker-v2.py','numerical-controller-v2.py'):
        out=subprocess.run([sys.executable,str(HERE/(PREFIX+suffix))],capture_output=True,text=True,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'),timeout=10,check=True)
        check(json.loads(out.stdout)['GPU_calls']==0)
    check('torch' not in sys.modules and 'triton' not in sys.modules)
    paths=[HERE/(PREFIX+n) for n in ('numerical-worker-v2.py','numerical-controller-v2.py',
        'numerical-PREP-build-v3.py','numerical-CPUproof-v2.py','fixture-bit-statistics-v1.py','fixture-bit-statistics-v1.json')]
    proof=dict(schema='baseline32k_large_masked_case_retry_CPUproof_v2',passed=True,checks=checks,
        rejected_mutations=mutations,seconds=time.monotonic()-began,GPU_calls=0,framework_imports=0,
        actual_fixture_payload_reads=0,authority_or_dispatch_calls=0,
        source_inverse_verified=True,source_sha256={str(p):worker.sha(p) for p in paths},
        scope='New case roles and child routing only; unchanged candidate/contraction/FP32 policy/native ingress reuse v1 proof.',
        zero_case_general_VJP_qualified=False,actual_CUDA_numerics_timing_pending=True)
    worker.write(HERE/(PREFIX+'numerical-CPUproof-v2.json'),proof)
    prepared=builder.build();worker.validate_plan(prepared,dict(prepared,default_off=False,dispatch_allowed=True,
        root_admission=admitted['root_admission']))
    worker.write(worker.PREP,prepared)
    print(json.dumps(dict(passed=True,checks=checks,mutations=mutations,seconds=proof['seconds'],
        PREP_sha256=worker.sha(worker.PREP))))


if __name__=='__main__':main()
