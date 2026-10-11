"""Bounded source/selector/public-namespace proof; no actual CUDA semantics."""
import copy
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-sparse-stage-'


def load(name,suffix):
    spec=importlib.util.spec_from_file_location(name,HERE/(PREFIX+suffix))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def run():
    start=time.monotonic(); checks=[]
    def check(value,label):
        if not value: raise AssertionError(label)
        checks.append(label)
    worker=load('stage_proof_worker','worker-v1.py')
    controller=load('stage_proof_controller','controller-v1.py')
    operation=worker.operation
    core,pointwise,_=operation.sources(); original_core,original_pointwise,_=operation.original.sources(False)
    inverse=core
    for before,after in reversed(operation.EDITS): inverse=inverse.replace(after,before,1)
    check(inverse==original_core,'Whole native math inverse, including original masks/centering/add order')
    check(pointwise==original_pointwise,'Original dS packing kernel and geometry unchanged')
    check(len(operation.Y_ROWS)==15 and len(set(operation.Y_ROWS))==15,'All15 prescribed forward rows')
    check(len(operation.GQ_ROWS)==8 and len(set(operation.GQ_ROWS))==8,'First8 distinct original gQ outlier rows')
    capture=object.__new__(operation.Capture)
    selected={phase:[] for phase in ('forward','backward')}
    payload_bytes=2*(4*1924*512*2)
    for phase in selected:
        for startrow in range(0,1924,256):
            end=min(startrow+256,1924)
            for head in range(0,32,8):
                rows=capture.selected(phase,startrow,end,head,8)
                selected[phase].extend(rows)
                for position,h in rows:
                    check(startrow<=position<end and head<=h<head+8,'Exact native tile/group row owner')
                    payload_bytes += (12*end+1024 if phase=='forward' else 16*end+1028)
    check(set(selected['forward'])==set(operation.Y_ROWS) and len(selected['forward'])==15,
        'Every forward row once in actual original traversal')
    expected={(row%1924,row//1924) for row in operation.GQ_ROWS}
    check(set(selected['backward'])==expected and len(selected['backward'])==8,'Every gradient row once')
    check(payload_bytes<32*2**20,'Full native gK/gV plus sparse rows fit32MiB')
    check(worker.run.__globals__['operation'] is operation,'Actual worker body routes native diagnostic operation')
    check(worker.main.__globals__['run'] is worker.run,'Actual worker main routes new body')
    check(worker.main.__globals__['AP']==worker.AP and worker.main.__globals__['ENTRY']==worker.ENTRY,'Actual worker AP/entry route')
    check(controller.main.__globals__['worker'].ENTRY==worker.ENTRY,'Actual controller public child route')
    check(controller.main.__globals__['root_identity'].__globals__['worker'].ENTRY==worker.ENTRY,'Original root seven-FD gate routes exact new worker')
    check(worker.EXECUTION['worker_seconds']==30 and worker.EXECUTION['controller_seconds']==40
        and worker.EXECUTION['queue_seconds']==45,'Fixed resource deadlines')
    oldplan=worker.read(HERE/'baseline32k-large-attention-fused-op-integration-PREP-v1.json')
    prep=dict(oldplan,stage_scope='native_sparse_stage_diagnostic',native_sparse_stage_capture=operation.CAPTURE,
        job_label='baseline32k-large-attention-sparse-stage1924-AD102-v1',
        execution=worker.EXECUTION,cost=operation.LIMITS,policy=operation.POLICY,timeout_seconds=45)
    packet=dict(prep,default_off=False,dispatch_allowed=True,
        root_admission=dict(review={},attempt_id='0'*32,admitted=True))  # RAM schema exercise, never authority.
    check(worker.validate_plan(prep,packet) is packet,'Actual inherited metadata validator accepts unchanged represented input/cost')
    for name,value in (('timeout_seconds',120),('native_sparse_stage_capture',{}),('stage_scope','qualified_training')):
        bad=copy.deepcopy(packet);bad[name]=value
        try: worker.validate_plan(prep,bad)
        except (ValueError,AssertionError): pass
        else: raise AssertionError('Protected field '+name)
        checks.append('Rejected protected '+name)
    for module in (worker,controller):
        argv=sys.argv;sys.argv=[str(module.__file__)]
        try:
            with redirect_stdout(io.StringIO()) as output: module.main()
            check(json.loads(output.getvalue())['default_off'] is True,'Actual public default-off main')
        finally: sys.argv=argv
    check(not any(n in sys.modules for n in ('torch','triton','numpy','cupy')),'No framework or payload reader imported')
    pins={str(HERE/(PREFIX+n)):hashlib.sha256((HERE/(PREFIX+n)).read_bytes()).hexdigest()
        for n in ('operation-v1.py','worker-v1.py','controller-v1.py','PREP-build-v1.py','CPUproof-v1.py')}
    result=dict(passed=True,checks=checks,check_count=len(checks),seconds=time.monotonic()-start,
        source_sha256=pins,GPU_calls=0,framework_imports=0,authority_calls=0,fixture_payload_reads=0,
        expected_capture_payload_bytes=payload_bytes,
        earlier_CPU_check_failure='Unfrozen proof incorrectly assumed position-sorted traversal; original traversal groups heads within each query tile. Fixed only set/count assertion; no runtime source change.',
        scope='Source inverse, scalar row ownership and actual public namespaces only; no GPU/numerical/performance or admission qualification')
    path=HERE/(PREFIX+'CPUproof-v1.json')
    with path.open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False);handle.write('\n')
    print(json.dumps(dict(path=str(path),passed=True,checks=len(checks),seconds=result['seconds'])))


if __name__=='__main__':run()
