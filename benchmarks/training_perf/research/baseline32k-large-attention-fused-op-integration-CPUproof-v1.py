"""Narrow new namespace/length/source-inverse check; no arithmetic stand-in claim."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-fused-op-'
START=time.monotonic()


def load(suffix):
    spec=importlib.util.spec_from_file_location(suffix,HERE/(PREFIX+suffix+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


worker=load('integration-worker-v1');controller=load('integration-controller-v1');builder=load('integration-PREP-build-v1')
plan=builder.build(include_proof=False)


def admitted(p):return dict(p,default_off=False,dispatch_allowed=True,root_admission=dict(review={},attempt_id='0'*32,admitted=True))


worker.validate_plan(plan,admitted(plan))
checks=['actualheldmetadata_shape_mask_scale_reference_failure_join']
for fused in (False,True):
    core,pointwise,_=worker.operation.sources(fused)
    ast.parse(core);ast.parse(pointwise)
    original_core,original_point,_=(worker.operation.candidate.sources() if fused else worker.operation.candidate.native().sources())
    lengths=worker.operation.candidate.native().LENGTHS
    assert core.replace(f'q.shape[2] not in {(1924,*lengths)!r}',f'q.shape[2] not in {lengths!r}',1)==original_core
    assert pointwise.replace(f'total not in {(1924,*lengths)!r}',f'total not in {lengths!r}',1)==original_point
    checks.append('actual_'+('fused' if fused else 'native')+'_wholegeometry_only_inverse')
assert worker.run.source_inverse_verified and controller.main.source_inverse_verified
assert worker.main.__globals__['run'] is worker.run and worker.admission.__globals__['AP']==worker.AP
assert controller.main.__globals__['worker'] is controller.worker
assert controller.main.__globals__['WORKER']==worker.ENTRY
assert controller.main.__globals__['__file__']==str(HERE/(PREFIX+'integration-controller-v1.py'))
assert worker.operation.run.source_inverse_verified
assert worker.operation.run.__globals__['POLICY']['exact_zero_reference_row_failures_max']==0
assert worker.operation.run.__globals__['errors'] is worker.operation.errors
checks.extend(['actualoriginal_worker_body_ingress_inverse','actualoriginal_controller_body_inverse',
    'actual_public_main_child_AP_source_routes','strict_zero_rows_first_failure_and_same_FW_VJP_body'])
mutations=0
for key,value in [('mask_length',1923),('groups',4),('scaling',0.5),('window',1024),('global_target_tokens',0)]:
    changed=copy.deepcopy(plan);changed['fixture_metadata'][key]=value
    try:worker.validate_plan(changed,admitted(changed))
    except ValueError:mutations+=1
    else:raise AssertionError('Protected actual fixture field accepted: '+key)
changed=copy.deepcopy(plan);changed['retained_FP32_reference']['sha256']='0'*64
try:worker.validate_plan(changed,admitted(changed))
except ValueError:mutations+=1
else:raise AssertionError('Changed reference accepted')
for suffix in ('integration-v1','integration-worker-v1','integration-controller-v1'):
    process=subprocess.run([sys.executable,str(HERE/(PREFIX+suffix+'.py'))],capture_output=True,text=True,timeout=10)
    assert process.returncode==0 and json.loads(process.stdout)['default_off'] is True
    checks.append(suffix+'_actualdefaultoff')
assert not any(n in sys.modules for n in ('torch','triton','safetensors','numpy','gpu_queue'))
paths=[HERE/(PREFIX+n+'.py') for n in ('integration-v1','integration-worker-v1','integration-controller-v1',
    'integration-PREP-build-v1','integration-CPUproof-v1')]
proof=dict(passed=True,schema='historical1924_current_attention_integration_CPUproof_v1',
    checks_count=len(checks),checks=checks,rejected_mutations=mutations,seconds=time.monotonic()-START,
    source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},GPU_calls=0,
    framework_imports=0,fixture_payload_reads=0,authority_calls=0,numerical_qualified=False,
    scope='Actual new private source inverses/public child routes and held source/metadata contracts only. No CUDA/fixture decoding/arithmetic/performance qualification.')
proof_path=HERE/(PREFIX+'integration-CPUproof-v1.json')
with proof_path.open('x') as h:json.dump(proof,h,indent=2);h.write('\n')
prepared=builder.build();worker.validate_plan(prepared,admitted(prepared))
prep_path=worker.PREP
with prep_path.open('x') as h:json.dump(prepared,h,indent=2);h.write('\n')
print(json.dumps(dict(passed=True,checks=len(checks),mutations=mutations,seconds=proof['seconds'],
    PREP_sha256=hashlib.sha256(prep_path.read_bytes()).hexdigest())))
