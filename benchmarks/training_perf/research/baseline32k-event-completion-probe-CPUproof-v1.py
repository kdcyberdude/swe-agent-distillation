"""Source/actual guard/query scalar semantics; no tensor or authority imports."""
import ast
import copy
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import FunctionType,ModuleType,SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-event-completion-probe-'
def load(name,suffix):
    spec = importlib.util.spec_from_file_location(name,HERE/(PREFIX+suffix))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={43}
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    began = time.monotonic(); checks=[]; mutations=[]
    def check(ok,name):
        if not ok: raise ValueError(name)
        checks.append(name)
    worker = load('completion_proof_worker','worker-v1.py'); operation=worker.operation
    builder = load('completion_proof_builder','PREP-build-v1.py')
    controller = load('completion_proof_controller','controller-v1.py')
    root = load('completion_proof_root','root-v1.py')
    plan = builder.build(include_proof=False)
    admitted = dict(plan,default_off=False,dispatch_allowed=True,root_admission=dict(review={},attempt_id='0'*32,admitted=True))
    check(worker.validate_plan(plan,admitted) is admitted,'Actual original full/tail fixture/finite metadata guard accepts exact held packet')
    check(worker.run.__code__ is worker.old.run.__code__ and worker.identity_gate.__code__ is worker.old.identity_gate.__code__,'Original runtime loading/finite/identity/cleanup function code retained')
    check(controller.main.__code__ is controller.old.main.__code__ and root.admit.source_inverse_verified,'Original controller and exact root45s private-source inverse retained')
    check(root.admit.__globals__['worker'] is root.worker and root.admit.__globals__['PREFIX']==PREFIX,'Actual root worker/AP/PREP/output routes')
    source = inspect.getsource(operation.run)
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
    check(sum(n.func.attr=='synchronize' for n in calls)==2,'Only original pre/post operation CUDA fences in paired batch')
    check(sum(n.func.attr=='Event' for n in calls)==2 and sum(n.func.attr=='record' for n in calls)==2,'Same two fresh recorded timing handles; no reuse/capture')
    check(sum(n.func.attr=='native_serial' for n in calls)==1 and sum(n.func.attr=='contraction' for n in calls)==1
        and not any(n.func.attr in ('fp32_reference','errors') for n in calls),'Original native/fused bodies reused; no oracle/numerical kernel requalification')
    class Status:
        cuda_event=17
        def __init__(self,statuses): self.statuses=iter(statuses); self.calls=0
        def query(self):
            self.calls+=1; value=next(self.statuses)
            if isinstance(value,Exception):raise value
            return value
    native=Status([False,True]); wrapper=operation.QueryWitness(native)
    before=time.monotonic_ns(); after=time.monotonic_ns()
    check(wrapper.query() is False and wrapper.query() is True and native.calls==2,'Exactly one native query per wrapper call with retained statuses')
    queries=wrapper.queries
    row=dict(before_record_ns=before,after_record_ns=after,completion_lower_ns=queries[0]['before_ns'],
        completion_upper_ns=queries[1]['after_ns'],error=None)
    check(operation.assess_marker(row,queries,False)['passed'],'Actual scalar NOT_READY/SUCCESS envelope acceptance')
    unknown=dict(row,completion_upper_ns=None)
    check(not operation.assess_marker(unknown,queries,False)['passed'],'Missing completion remains unknown/reject')
    check(not operation.assess_marker(row,queries,True)['passed'],'Bounded query-wrapper overflow remains unknown/reject')
    changed=copy.deepcopy(queries); changed[0]['before_ns']=after+10_000_001
    check(not operation.assess_marker(row,changed,False)['passed'],'Initial scheduling delay beyond predetermined limit rejects')
    wide=dict(row,completion_upper_ns=row['completion_lower_ns']+10_000_001)
    check(not operation.assess_marker(wide,queries,False)['passed'],'Predetermined wide completion envelope rejects')
    reversed_row=dict(row,completion_upper_ns=row['completion_lower_ns']-1)
    check(not operation.assess_marker(reversed_row,queries,False)['passed'],'Reversed completion envelope rejects')
    failing=operation.QueryWitness(Status([ValueError('witness')]))
    try:failing.query()
    except ValueError:pass
    check(failing.queries[0]['ready'] is None and failing.queries[0]['error'],'Actual query exception remains retained unknown')
    overflow=operation.QueryWitness(Status([False]*129))
    for _ in range(129):overflow.query()
    check(len(overflow.queries)==128 and overflow.overflow and overflow.event.calls==129,'Actual query storage stays bounded while native query delegation persists')
    for key in plan:
        changed=copy.deepcopy(admitted);changed[key]=not changed[key] if key in ('default_off','dispatch_allowed') else ('__invalid__' if changed[key] is None else None)
        try:worker.validate_plan(plan,changed)
        except (ValueError,TypeError,KeyError):mutations.append(key)
        else:raise ValueError('Protected mutation accepted: '+key)
    class LeaseBoundary(Exception):pass
    admissions=[];leases=[]
    base=ModuleType('pm_sft_pcie_controller_v1');base.LAB=worker.ROOT/'grpo_workstation_lab'
    def lease_boundary(lab,UUIDs):leases.append(UUIDs);raise LeaseBoundary()
    base.inherited_leases=lease_boundary
    previous_base=sys.modules.get(base.__name__);previous_argv=sys.argv;sys.modules[base.__name__]=base
    try:
        with tempfile.TemporaryDirectory(prefix='completion-CPU-prefix-') as temporary:
            def retained_admission(path):admissions.append(path);return admitted
            scope=dict(controller.main.__globals__,worker=SimpleNamespace(AP=worker.AP,admission=retained_admission,require=worker.require))
            dispatch=FunctionType(controller.main.__code__,scope,'actual_controller_prefix')
            sys.argv=[str(HERE/(PREFIX+'controller-v1.py')),'--run','--output',str(Path(temporary)/'output')]
            try:dispatch()
            except LeaseBoundary:pass
            else:raise ValueError('Controller did not reach inherited boundary')
        check(admissions==[worker.AP] and leases==[admitted['GPU_UUIDs']],'Actual controller prefix routes current AP to inherited seven-FD boundary')
    finally:
        sys.argv=previous_argv
        if previous_base is None:sys.modules.pop(base.__name__,None)
        else:sys.modules[base.__name__]=previous_base
    for suffix in ('worker-v1.py','controller-v1.py','root-v1.py','operation-v1.py'):
        for args in ([],['--help']) if suffix!='operation-v1.py' else ([],):
            result=subprocess.run([sys.executable,'-B',str(HERE/(PREFIX+suffix)),*args],capture_output=True,text=True,timeout=10,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
            check(result.returncode==0 and ('default_off' in result.stdout if not args else 'usage:' in result.stdout),'Actual default-off/help '+suffix+str(args))
    check(not any(n in sys.modules for n in ('torch','triton','pynvml','cupy')),'No framework/hardware API imported')
    files=[HERE/(PREFIX+n+'-v1.py') for n in builder.SOURCE_NAMES]
    proof=dict(schema='baseline32k_event_completion_probe_CPUproof_v1',passed=True,checks=checks,protected_mutations=mutations,
        check_count=len(checks),mutation_count=len(mutations),seconds=time.monotonic()-began,GPU_calls=0,framework_imports=0,
        fixture_payload_reads=0,authority_calls=0,source_sha256={str(p):worker.sha(p) for p in files},
        actual_GPU_clock_or_progress_or_overhead_qualified=False)
    path=HERE/(PREFIX+'CPUproof-v1.json');worker.write(path,proof);worker.write(worker.PREP,builder.build())
    print(json.dumps(dict(passed=True,checks=len(checks),mutations=len(mutations),seconds=proof['seconds'],proof_sha256=worker.sha(path),PREP_sha256=worker.sha(worker.PREP))))


if __name__=='__main__':run()
