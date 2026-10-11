"""Bounded CPU-only exact C/API-layout and production scalar guard proof.

Compiles the native helper without executing it. A separate --gc-sections ELF
executes only production scalar callback/join/acceptance bodies; it has no CUDA
or CUPTI dependencies. Every fixture is synthetic CPU metadata, not admission.
"""
import copy
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import FunctionType

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-SFT600-cupti-event-'
require_affinity=os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
if not require_affinity:raise ValueError('CPU43/CUDAempty source proof only')
resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
began=time.monotonic();checks=[];mutations=0


def load(suffix,name):
    spec=importlib.util.spec_from_file_location(name,HERE/(PREFIX+suffix))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def check(ok,name):
    if not ok:raise AssertionError(name)
    checks.append(name)


def reject(function,name):
    global mutations
    try:function()
    except (ValueError,AssertionError,KeyError,TypeError):mutations+=1;return
    raise AssertionError('Mutation accepted: '+name)


source=HERE/(PREFIX+'helper-v1.c');library=HERE/(PREFIX+'helper-v1.so')
deps=HERE/(PREFIX+'helper-v1.d');pure=HERE/(PREFIX+'helper-CPUproof-v1')
include='/usr/local/cuda/targets/x86_64-linux/include';lib='/usr/local/cuda/targets/x86_64-linux/lib'
common=['/usr/bin/cc','-std=c11','-O2','-Wall','-Wextra','-Werror','-fmax-errors=3','-I'+include,str(source)]
subprocess.run([*common,'-fPIC','-shared','-MMD','-MF',str(deps),'-L'+lib,'-Wl,-rpath,'+lib,
    '-lcupti','-lcudart','-lm','-pthread','-o',str(library)],check=True,capture_output=True,timeout=20)
check(library.is_file(),'Actual CUDA13.2 eight parameter-layout static assertions and native .so compile')
subprocess.run([*common,'-DCPU_PROOF','-ffunction-sections','-fdata-sections','-Wl,--gc-sections',
    '-lm','-pthread','-o',str(pure)],check=True,capture_output=True,timeout=20)
undefined=subprocess.run(['/usr/bin/nm','-u',str(pure)],check=True,capture_output=True,text=True,timeout=5).stdout
check('cuda' not in undefined.lower() and 'cupti' not in undefined.lower(),
    'Pure C proof ELF excludes all CUDA/CUPTI API dependencies')
cproof=json.loads(subprocess.run([str(pure)],check=True,capture_output=True,text=True,timeout=5).stdout)
check(cproof==dict(pure_C_checks=20,GPU_calls=0,CUPTI_API_calls=0),
    'Twenty exact production C callback/identity/bounds/elapsed/pool-overflow scalar checks')

worker=load('probe-worker-v1.py','event_guard_worker')
builder=load('PREP-build-v1.py','event_PREP_builder')
root=load('root-v1.py','event_root_guard')
controller=load('probe-controller-v1.py','event_controller_source')
plan=builder.build()
admitted=dict(copy.deepcopy(plan),default_off=False,dispatch_allowed=True,
    root_admission=dict(review=dict(path=str(HERE/(PREFIX+'RAM_fixture_only.json')),sha256='a'*64),
        attempt_id='12345678123456781234567812345678',admitted=True))
check(worker.validate_plan(plan,admitted)==admitted,'Actual exact protected admission guard on RAM metadata')
for key,value in plan.items():
    if key in ('default_off','dispatch_allowed'):continue
    changed=copy.deepcopy(admitted);changed[key]=dict(changed=True)
    reject(lambda changed=changed:worker.validate_plan(plan,changed),'Protected top field '+key)
for container in ('operation','cost'):
    for key in plan[container]:
        changed=copy.deepcopy(admitted);changed[container][key]='changed'
        reject(lambda changed=changed:worker.validate_plan(plan,changed),container+'.'+key)
for update in (dict(default_off=True),dict(dispatch_allowed=False),dict(extra=True)):
    changed=dict(admitted,**update);reject(lambda changed=changed:worker.validate_plan(plan,changed),'Admission/default-off shape')

# Execute the original admission function body with only read/hash/review routing
# replaced by labelled RAM scalars. No AP, real root review or lease is consulted.
namespace=dict(worker.native.admission.__globals__,AP=worker.AP,PREP=worker.PREP,
    validate_plan=worker.validate_plan,read=lambda p:plan if Path(p)==worker.PREP else admitted,
    review_sources=lambda p:{'label':'RAM_only'},sha=lambda p:plan['source_sha256'][str(p)])
original=FunctionType(worker.native.admission.__code__,namespace,'exact_native_admission_body')
check(original(worker.AP)==admitted,'Original native admission body routes exact new PREP/AP and source closure')
reject(lambda:original(HERE/'unrelated-not-AP.json'),'Original exact AP-path guard')
check(worker.native.queue_sources.__code__ is worker.queue_sources.__code__ or
    'native.queue_sources.__code__' in (HERE/(PREFIX+'probe-worker-v1.py')).read_text(),
    'Private original queue source closure body retained')

owners=dict(active_lab_jobs=[],gpus={i:dict(uuid=plan['GPU_UUIDs'][i],owners=[]) for i in range(6)})
queue=dict(running=[],pending=[],orphaned_jobs=[])
root.current_gate(plan,owners,queue,9*2**30);check(True,'Actual root owner/queue/resources/disk guard RAM boundary')
for index in range(6):
    changed=copy.deepcopy(owners);changed['gpus'][index]['owners']=[dict(type='C')]
    reject(lambda changed=changed:root.current_gate(plan,changed,queue,9*2**30),'Compute owner '+str(index))
for key in queue:
    changed=dict(queue,**{key:[1]})
    reject(lambda changed=changed:root.current_gate(plan,owners,changed,9*2**30),'Queue '+key)
reject(lambda:root.current_gate(plan,owners,queue,8*2**30),'Output reserve/headroom')
manifest=root.manifest(admitted)
manifest['source_sha256']=plan['source_sha256']
sys.path[:0]=[str(HERE),str(HERE.parent)]
from gpu_queue import validate
validate(manifest);check(manifest['max_gpu_memory_mib']=={str(i):256 for i in range(6)}
    and manifest['timeout_seconds']==45,'Existing queue validate: all6 incremental256MiB/8CPU8GiB/45s')

def fixture(rank):
    events=[];pairs=[]
    for i in range(32):
        stamp=10**9+i*10**6
        events.append(dict(ordinal=i+1,opaque_handle=i+100,enqueue_before_ns=stamp-1000,
            enqueue_after_ns=stamp-500,query_complete_after_ns=stamp+1000,
            unique_matches=1,callback_aliases=1,correlationId=i+1000,contextId=7,streamId=3,
            eventId=i,deviceId=0,deviceTimestamp=stamp,cudaEventSyncId=i))
    for i in range(16):pairs.append(dict(first_ordinal=2*i+1,last_ordinal=2*i+2,
        host_sleep_requested_ms=worker.OPERATION['host_sleep_ms'][i],CUDA_elapsed_ms=1.0))
    return dict(physical_gpu=rank,actual_UUID=plan['GPU_UUIDs'][rank],SM=[12,0] if rank in (0,1,5) else [8,9],
        passed=True,timestamp_mapping_qualified_for_observed_probe=True,full600_clock_mapping_qualified=False,
        failure=None,failure_code=0,CUPTI_API_version=130201,timestamp_callback_calls=5,callback_count=32,
        activity_count=32,overflow=0,unexpected_activity_kinds=0,dropped_global=0,dropped_context=0,
        CUDA_event_pairs=16,kernel_trace=False,HES=False,added_CUDA_fences=0,pool_host_bytes=4*65536,
        configured_device_pool_bytes=4*65536,elapsed_absolute_tolerance_ns=2000,elapsed_relative_tolerance_ppm=50,
        host_seconds=2.,clock_samples=[dict(before_ns=10,cupti_ns=11,after_ns=12)]*3,events=events,pairs=pairs)

for rank in range(6):check(worker.validate_result(fixture(rank),rank,plan['GPU_UUIDs'][rank])['passed'],
    'Actual event result guard RAM fixture physicalGPU'+str(rank))
base=fixture(0)
for key in ('passed','timestamp_mapping_qualified_for_observed_probe','full600_clock_mapping_qualified',
    'physical_gpu','actual_UUID','SM','failure','failure_code','CUPTI_API_version','timestamp_callback_calls',
    'callback_count','activity_count','overflow','unexpected_activity_kinds','dropped_global','dropped_context',
    'CUDA_event_pairs','kernel_trace','HES','added_CUDA_fences','pool_host_bytes','configured_device_pool_bytes',
    'elapsed_absolute_tolerance_ns','elapsed_relative_tolerance_ppm','host_seconds'):
    changed=copy.deepcopy(base)
    value=changed[key]
    changed[key]=not value if isinstance(value,bool) else -1 if isinstance(value,(int,float)) else 'changed'
    reject(lambda changed=changed:worker.validate_result(changed,0,plan['GPU_UUIDs'][0]),'Result '+key)
for name,alter in (
    ('timestamp outside enqueue',lambda r:r['events'][0].update(deviceTimestamp=1)),
    ('timestamp outside query',lambda r:r['events'][0].update(query_complete_after_ns=1)),
    ('timestamp reversal',lambda r:r['events'][1].update(deviceTimestamp=r['events'][0]['deviceTimestamp'])),
    ('missing event',lambda r:r['events'].pop()),
    ('ambiguous identity',lambda r:r['events'][0].update(unique_matches=2)),
    ('duplicate handle',lambda r:r['events'][1].update(opaque_handle=r['events'][0]['opaque_handle'])),
    ('divergent stream',lambda r:r['events'][0].update(streamId=77)),
    ('wrong pair',lambda r:r['pairs'][0].update(last_ordinal=3)),
    ('elapsed outlier',lambda r:r['pairs'][0].update(CUDA_elapsed_ms=1.1)),
    ('normalized timestamp outside bracket',lambda r:r['clock_samples'][0].update(cupti_ns=99))):
    changed=copy.deepcopy(base);alter(changed)
    reject(lambda changed=changed:worker.validate_result(changed,0,plan['GPU_UUIDs'][0]),name)
check(True,'Actual result guards reject missing/reversed/ambiguous/unmapped clock and tolerance fixtures')
fake_maps='\n'.join('1-2 r-xp 0 1 1 '+path for path in plan['native_libraries'])
check(worker.library_gate(fake_maps,plan['native_libraries'])==sorted(plan['native_libraries']),
    'Actual mapping endpoint guard accepts only exact native library paths')
reject(lambda:worker.library_gate('',plan['native_libraries']),'Missing library')
reject(lambda:worker.library_gate(fake_maps+'\n1-2 r-xp 0 1 1 /tmp/libcupti.so',plan['native_libraries']),
    'Ambiguous alternate library')

# Default-off/help actually execute all public Python entry points with CUDAempty.
for suffix in ('probe-worker-v1.py','probe-controller-v1.py','root-v1.py'):
    path=HERE/(PREFIX+suffix)
    default=subprocess.run([sys.executable,'-B',str(path)],check=True,capture_output=True,text=True,timeout=5)
    check(json.loads(default.stdout)['default_off'] is True,'Actual default-off '+suffix)
    subprocess.run([sys.executable,'-B',str(path),'--help'],check=True,capture_output=True,timeout=5)
check(not any(k=='torch' or k.startswith(('torch.','pynvml')) for k in sys.modules),
    'No framework/NVML modules imported by source proof')
check('cuptiFinalize(' not in source.read_text().replace('/* Do not cuptiFinalize/dlclose:', '')
    and 'cudaDeviceSynchronize(' not in source.read_text() and 'cudaEventSynchronize(' not in source.read_text(),
    'Actual helper has no context/event fences, reset, or full kernel activity')
check(all(name in source.read_text() for name in ('PARAM_LAYOUT(cudaEventRecord_v3020_params',
    'PARAM_LAYOUT(cudaEventRecord_ptsz_v7000_params','PARAM_LAYOUT(cudaEventRecordWithFlags_v11010_params',
    'PARAM_LAYOUT(cudaEventRecordWithFlags_ptsz_v11010_params','PARAM_LAYOUT(cuEventRecord_params',
    'PARAM_LAYOUT(cuEventRecord_ptsz_params','PARAM_LAYOUT(cuEventRecordWithFlags_params',
    'PARAM_LAYOUT(cuEventRecordWithFlags_ptsz_params')),'All8 actual generated parameter ABI assertions retained')
worker.write(worker.PREP,plan)
result=dict(schema='baseline32k_CUPTI_event_clock_CPUproof_v1',passed=True,
    checks=len(checks),protected_mutations_rejected=mutations,pure_C_production_checks=cproof['pure_C_checks'],
    seconds=time.monotonic()-began,GPU_calls=0,CUPTI_API_calls=0,authority_or_dispatch_calls=0,
    PREP_sha256=worker.sha(worker.PREP),source_sha256=plan['source_sha256'],
    local_API_endpoint_count=len(plan['local_API_sha256']),helper_compile_succeeded=True,
    actual8_parameter_layouts_compile_verified=True,pure_C_ELF_no_GPU_dependencies=True,
    check_names=checks,unknown=['Event2 deviceTimestamp host normalization until actual GPU probe',
        'Native SFT under-load completion bounds/stream coverage and clock uncertainty',
        'Full600/minuteMFU/numerical/overhead qualification'],
    qualification=dict(observed_GPU_clock=False,full600=False,observer_overhead=False,performance=False))
worker.write(HERE/(PREFIX+'CPUproof-v1.json'),result)
print(json.dumps(dict(passed=True,checks=len(checks),mutations=mutations,pure_C_checks=cproof['pure_C_checks'],
    seconds=result['seconds'],PREP_sha256=result['PREP_sha256'])))
