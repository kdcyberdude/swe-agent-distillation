"""Bounded actual public routes and source inverse; no tensor or framework work."""
import ast
import copy
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-fused-direct-delta-'


def load(name,suffix):
    spec=importlib.util.spec_from_file_location(name,HERE/(PREFIX+suffix))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def run():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or os.sched_getaffinity(0)!={44}:
        raise ValueError('Source-only isolated CPU44')
    start=time.monotonic();checks=[]
    def check(ok,label):
        if not ok:raise AssertionError(label)
        checks.append(label)
    worker=load('_direct_delta_proof_worker','worker-v1.py')
    controller=load('_direct_delta_proof_controller','controller-v1.py')
    builder=load('_direct_delta_proof_builder','PREP-build-v1.py')
    plan=builder.build(include_proof=False)
    packet=dict(plan,default_off=False,dispatch_allowed=True,
        root_admission=dict(review={},attempt_id='0'*32,admitted=True))  # RAM schema only; never authority.
    check(worker.validate_plan(plan,packet) is packet,'Actual inherited source/input/native-baseline/cost validation')
    for field,bad in (('timeout_seconds',120),('direct_delta_contract',{}),('native_VJP_baseline',{})):
        altered=copy.deepcopy(packet);altered[field]=bad
        try:worker.validate_plan(plan,altered)
        except (ValueError,KeyError):checks.append('Reject protected '+field)
        else:raise AssertionError('Accepted protected '+field)
    check(worker.run.source_inverse_verified,'Complete original worker source inverse outside exact output/load seams')
    check(worker.run.__globals__['operation'] is worker.operation,'Actual worker body resolves only new operation')
    check(worker.run.__globals__['read_native_baseline'] is worker.read_native_baseline,'Actual worker baseline reader route')
    check(worker.main.__globals__['run'] is worker.run and worker.main.__globals__['AP']==worker.AP
        and worker.main.__globals__['ENTRY']==worker.ENTRY,'Actual worker main/AP/entry identity')
    check(controller.main.__globals__['worker'].ENTRY==worker.ENTRY
        and controller.main.__globals__['WORKER']==worker.ENTRY,'Actual controller child path')
    check(controller.main.__globals__['root_identity'].__globals__['worker'].ENTRY==worker.ENTRY,
        'Original root seven-FD/source/PID checks resolve new worker')
    check(worker.EXECUTION['worker_seconds']==30 and worker.EXECUTION['controller_seconds']==40
        and worker.EXECUTION['queue_seconds']==45 and worker.operation.LIMITS['GPU_peak_reserved_bytes']==4*2**30,
        'Fixed30/40/45s4GiBdevice8GiBhost scope')
    tree=ast.parse((HERE/(PREFIX+'operation-v1.py')).read_text())
    run_tree=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    calls=[n for n in ast.walk(run_tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
    check(sum(n.func.attr=='vjp' for n in calls)==1 and not any(n.func.attr=='forward' for n in calls),
        'Exactly one candidate VJP and no standalone forward')
    check(not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='reference'
        for n in ast.walk(run_tree)),'No native or FP32 reference operation call')
    check(worker.operation.CONTRACT['native_VJP_calls']==0 and worker.operation.CONTRACT['FP32_reference_calls']==0,
        'Declared no-rerun contract')
    original=worker.operation.original
    core,pointwise,provider=original.sources(True)
    candidate_core,candidate_pointwise,candidate_provider=original.candidate.sources()
    lengths=original.candidate.native().LENGTHS
    check(core.replace(f'q.shape[2] not in {(1924,*lengths)!r}',f'q.shape[2] not in {lengths!r}',1)==candidate_core
        and pointwise.replace(f'total not in {(1924,*lengths)!r}',f'total not in {lengths!r}',1)==candidate_pointwise,
        'Original candidate arithmetic/mask/pointwise/grid unchanged; held1924 predicate only')
    check(plan['native_VJP_baseline']['payload']['bytes']==16175200
        and len(plan['native_VJP_baseline']['gQ_samples'])==8,'Actual bounded earned baseline metadata')
    for module in (worker,controller):
        argv=sys.argv;sys.argv=[str(module.__file__)]
        try:
            with redirect_stdout(io.StringIO()) as captured:module.main()
            check(json.loads(captured.getvalue())['default_off'],'Actual public default-off main')
        finally:sys.argv=argv
    check(not any(n in sys.modules for n in ('torch','triton','numpy','cupy','pynvml')),
        'No framework/hardware/fixture payload import or execution')
    paths=[HERE/(PREFIX+n) for n in ('operation-v1.py','worker-v1.py','controller-v1.py','PREP-build-v1.py','CPUproof-v1.py')]
    result=dict(passed=True,checks=checks,check_count=len(checks),seconds=time.monotonic()-start,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},GPU_calls=0,
        framework_imports=0,authority_calls=0,fixture_payload_reads=0,
        scope='Source inverse, actual public routes, fixed cost and closed metadata only; no numerical/performance/admission qualification')
    path=HERE/(PREFIX+'CPUproof-v1.json')
    with path.open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False);handle.write('\n')
    print(json.dumps(dict(path=str(path),passed=True,checks=len(checks),seconds=result['seconds'])))


if __name__=='__main__':run()
