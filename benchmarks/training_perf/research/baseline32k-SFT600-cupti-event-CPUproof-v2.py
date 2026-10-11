"""Bounded source-only retry proof: unchanged C/math reused; actual new guards."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import FunctionType,SimpleNamespace,CodeType

HERE=Path(__file__).resolve().parent;PREFIX='baseline32k-SFT600-cupti-event-'
if os.sched_getaffinity(0)!={43} or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
    raise ValueError('CPU43/CUDAempty no-hardware source proof only')
resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
began=time.monotonic();checks=[];mutations=0
def load(suffix,name):
    spec=importlib.util.spec_from_file_location(name,HERE/(PREFIX+suffix))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def check(ok,name):
    if not ok:raise AssertionError(name)
    checks.append(name)
def reject(fn,name):
    global mutations
    try:fn()
    except (ValueError,AssertionError,TypeError,KeyError):mutations+=1;return
    raise AssertionError('Mutation accepted: '+name)

worker=load('probe-worker-v2.py','proof_event_worker2')
controller=load('probe-controller-v2.py','proof_event_controller2')
root=load('root-v2.py','proof_event_root2')
builder=load('PREP-build-v2.py','proof_event_builder2')
plan=builder.build()
admitted=dict(copy.deepcopy(plan),default_off=False,dispatch_allowed=True,root_admission=dict(
    review=dict(path=str(HERE/(PREFIX+'RAM_fixture_not_admission.json')),sha256='a'*64),
    attempt_id='12345678123456781234567812345678',admitted=True))
check(worker.validate_plan(plan,admitted)==admitted,'Actual retry protected admission guard')
check(worker.OPERATION is worker.old.OPERATION and worker.HELPER==worker.old.HELPER
    and worker.validate_result is worker.old.validate_result and worker.library_gate is worker.old.library_gate,
    'Exact frozen event math, helper binary, result and mapping guards reused')
for name in ('validate_plan','admission','queue_sources','run','main'):
    check(getattr(worker,name).__code__ is getattr(worker.old,name).__code__,
        'Unchanged actual worker function body '+name)
check(worker.admission.__globals__['AP']==worker.AP and worker.admission.__globals__['PREP']==worker.PREP
    and worker.main.__globals__['run'] is worker.run,'Actual new worker AP/PREP/run private namespace')
check(controller.main.source_inverse_verified and root.manifest.source_inverse_verified
    and root.admit.source_inverse_verified,'Byte-exact private source inverses for all declared retry edits')
check(controller.main.__globals__['WORKER']==worker.ENTRY
    and controller.main.__globals__['__file__']==str(HERE/(PREFIX+'probe-controller-v2.py')),
    'Actual controller worker argv/self path route')
for cost in (256,512,1025):
    changed=copy.deepcopy(admitted);changed['cost']['incremental_GPU_memory_MiB']['0']=cost
    reject(lambda changed=changed:worker.validate_plan(plan,changed),'Wrong per-card context cap')
for key in ('operation','source_sha256','local_API_sha256','resource_retry','reused_native_CPUproof'):
    changed=dict(admitted,**{key:{'changed':True}})
    reject(lambda changed=changed:worker.validate_plan(plan,changed),'Protected '+key)
for key,value in (('timeout_seconds',46),('default_off',True),('dispatch_allowed',False)):
    changed=dict(admitted,**{key:value})
    reject(lambda changed=changed:worker.validate_plan(plan,changed),'Protected '+key)
manifest=root.manifest(admitted);manifest['source_sha256']=plan['source_sha256']
sys.path[:0]=[str(HERE),str(HERE.parent)]
from gpu_queue import validate
validate(manifest)
check(manifest['max_gpu_memory_mib']=={str(i):1024 for i in range(6)}
    and manifest['timeout_seconds']==45 and manifest['cpu_threads']==8 and manifest['max_ram_gib']==8
    and str(HERE/(PREFIX+'probe-controller-v2.py')) in manifest['command'],
    'Existing queue schema and unchanged45s/8CPU8GiB route with1024MiB incremental cap')
check(root.main.__globals__['PROOF']==HERE/(PREFIX+'CPUproof-v2.json')
    and root.main.__globals__['admit'] is root.admit,'Actual root new proof/admission route')
owners=dict(active_lab_jobs=[],gpus={i:dict(uuid=plan['GPU_UUIDs'][i],owners=[]) for i in range(6)})
queue=dict(running=[],pending=[],orphaned_jobs=[])
root.current_gate(plan,owners,queue,9*2**30);check(True,'Original root owner/queue/disk gate on labelled RAM fixture')
changed=copy.deepcopy(owners);changed['gpus'][0]['owners']=[dict(type='C')]
reject(lambda:root.current_gate(plan,changed,queue,9*2**30),'Original compute-owner rejection')

def codes(code):
    yield code
    for value in code.co_consts:
        if isinstance(value,CodeType):yield from codes(value)
handler_code=next(c for c in codes(controller.main.__code__) if c.co_name=='terminated')
def cell(value):return (lambda:value).__closure__[0]
termination={'signal':None}
handler=FunctionType(handler_code,controller.main.__globals__,'actual_terminated',closure=(cell(termination),))
check(handler(15,None) is None and termination['signal']==15,'Actual TERM handler records flag without asynchronous exception')
check(handler(2,None) is None and termination['signal']==2,'Actual repeated INT handler keeps cleanup executable')

class Process:
    def __init__(self,pid,events,timeout=False):self.pid=pid;self.returncode=None;self.events=events;self.timeout=timeout
    def poll(self):return self.returncode
    def wait(self,timeout):
        self.events.append(('wait',self.pid,timeout))
        if self.timeout:raise subprocess.TimeoutExpired('CPU_fixture',timeout)
        self.returncode=-9;return self.returncode
class Handle:
    def __init__(self,events):self.events=events
    def close(self):self.events.append(('close',))
def cleanup_fixture(timeout=False,signum=15):
    events=[];written=[];clock=[0.]
    def now():clock[0]+=.1;return clock[0]
    namespace=dict(controller.finalize_owned.__globals__,
        os=SimpleNamespace(killpg=lambda pid,sig:events.append(('kill',pid,sig))),
        time=SimpleNamespace(monotonic=now))
    actual=FunctionType(controller.finalize_owned.__code__,namespace,'actual_cleanup')
    processes={i:Process(100+i,events,timeout and i==0) for i in range(3)}
    summary={'passed':True}
    initial={'gpus':{i:{'memory_mib':18} for i in range(6)}}
    actual(processes,[Handle(events)],summary,HERE,0,1024,{i:522 for i in range(6)},initial,
        {'signal':signum},lambda p,v:written.append((p,copy.deepcopy(v))))
    return events,written,summary
events,written,summary=cleanup_fixture()
check([e[0] for e in events[:3]]==['kill']*3
    and all(e[0]=='wait' for e in events[3:6]),'Actual cleanup kills all owned groups before any reap')
waits=[e[2] for e in events if e[0]=='wait']
check(0<waits[-1]<=waits[0]<=2,'Actual shared2s deadline rather than per-worker waits')
check(len(written)==1 and summary['passed'] is False and summary['cleanup_complete'] is True
    and summary['termination_signal']==15 and not summary['unreaped_owned_PIDs'],
    'Actual interrupted cleanup writes owned summary and preserves incomplete qualification')
events,written,summary=cleanup_fixture(timeout=True,signum=None)
check(len(written)==1 and summary['cleanup_complete'] is False and summary['passed'] is False
    and summary['unreaped_owned_PIDs']==[100] and len(summary['cleanup_errors'])==1,
    'Actual reap-timeout error cannot prevent summary; unreaped ownership remains explicit')
for suffix in ('probe-worker-v2.py','probe-controller-v2.py','root-v2.py'):
    path=HERE/(PREFIX+suffix)
    result=subprocess.run([sys.executable,'-B',str(path)],check=True,capture_output=True,text=True,timeout=5)
    check(json.loads(result.stdout)['default_off'] is True,'Actual default-off '+suffix)
    subprocess.run([sys.executable,'-B',str(path),'--help'],check=True,capture_output=True,timeout=5)
check(not any(n=='torch' or n.startswith(('torch.','pynvml')) for n in sys.modules),
    'Source proof has no framework/NVML imports or hardware libraries')
old_proof=worker.read(builder.OLD_PROOF)
check(old_proof['pure_C_production_checks']==20 and old_proof['actual8_parameter_layouts_compile_verified']
    and all(worker.sha(name)==digest for name,digest in old_proof['source_sha256'].items()),
    'Unchanged compiled C/API/body proof reused without repeating compilation or API calls')
worker.write(worker.PREP,plan)
result=dict(schema='baseline32k_CUPTI_event_clock_retry_CPUproof_v2',passed=True,
    checks=len(checks),protected_mutations_rejected=mutations,seconds=time.monotonic()-began,
    GPU_calls=0,CUPTI_API_calls=0,authority_or_dispatch_calls=0,PREP_sha256=worker.sha(worker.PREP),
    source_sha256=plan['source_sha256'],local_API_endpoint_count=len(plan['local_API_sha256']),
    unchanged_native_C_proof=plan['reused_native_CPUproof'],check_names=checks,
    actual_cleanup_body_exercised_on_CPU_metadata=True,
    qualification=dict(observed_GPU_clock=False,loaded_clock=False,full600=False,observer_overhead=False),
    unknown=['Actual Event2 host normalization until completed all6 retry',
        'Native loaded-work stream coverage/time uncertainty/overhead',
        'SIGKILL can prevent Python cleanup summary despite TERM/INT flag safety'])
worker.write(HERE/(PREFIX+'CPUproof-v2.json'),result)
print(json.dumps(dict(passed=True,checks=len(checks),mutations=mutations,seconds=result['seconds'],
    PREP_sha256=result['PREP_sha256'])))
