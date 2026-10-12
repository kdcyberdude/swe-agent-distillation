"""Original seven-FD numerical ingress, actual SM120 and frozen FA4 namespace."""
import importlib
import inspect
import math
import os
from pathlib import Path
import signal
import sys
import time
from types import FunctionType

prior=__import__('baseline32k-small-sft-window32k-diagnostic-worker-v2')
operation=__import__('baseline32k-small-sft-fa4-local32k-operation-v1')
config=__import__('baseline32k-fa4-sm120-config-v1')
observer=__import__('baseline32k-SFT600-observer-v1')
HERE,ROOT,native=prior.HERE,prior.ROOT,prior.native
require,read,write,sha,stable_stat,restore=(getattr(prior,n) for n in ('require','read','write','sha','stable_stat','restore'))
PREFIX='baseline32k-small-sft-fa4-local32k-'
ENTRY=Path(__file__).resolve();PREP=HERE/(PREFIX+'PREP-v1.json');AP=HERE/(PREFIX+'admitted-v1.json')
EXECUTION=dict(prior.EXECUTION,worker_seconds=100,controller_seconds=110,queue_seconds=120,
    host_RAM_bytes=8*2**30,active_compute_physical_gpu=0)
validate_plan=observer.private(prior.validate_plan,None,[("plan['active_compute_physical_gpu']==2",
    "plan['active_compute_physical_gpu']==0",1),("plan['timeout_seconds']==90","plan['timeout_seconds']==120",1),
    ('Exact ordinaryFalse70/80/90 all6/GPU2/4GiBhost8GiBdevice diagnostic',
     'Exact ordinaryFalse100/110/120 all6/GPU0/8GiBhost8GiBdevice FA4 diagnostic',1)],
    globals_override=dict(EXECUTION=EXECUTION,operation=operation))
dense_incoming_stride=prior.dense_incoming_stride
scope=dict(prior.scope,AP=AP,PREP=PREP,ENTRY=ENTRY,EXECUTION=EXECUTION,operation=operation,
    validate_plan=validate_plan,__file__=__file__,__doc__=__doc__)
for name in ('admission','queue_sources','identity_gate'):
    function=getattr(prior.old.old,name);scope[name]=FunctionType(function.__code__,scope,name,function.__defaults__,function.__closure__)
    globals()[name]=scope[name]

def resolve_backend(plan,output,deadline):
    require(not any(os.environ.get(name) for name in ('FLASH_ATTENTION_ARCH','CUTE_DSL_ARCH',
        'FLASH_ATTENTION_NUM_SMS','CUTE_DSL_PTXAS_PATH','QUACK_ARCH')),'Actual hardware architecture/compiler; no override')
    record=plan['FA4_overlay'];require(sha(record['path'])==record['sha256'],'Frozen complete namespace package record')
    overlay=read(record['path']);require(overlay['revision']==config.UPSTREAM_REVISION
        and len(overlay['files'])==60 and all(sha(row['path'])==row['sha256'] for row in overlay['files']),
        'Exact complete60-file upstream source namespace')
    require(not any(name=='flash_attn' or name.startswith('flash_attn.') for name in sys.modules),
        'One dedicated original namespace; no installed/previous FA binding')
    cache=output/'fa4-cache';cache.mkdir(exist_ok=False)
    os.environ['CUTE_DSL_CACHE_DIR']=str(cache);os.environ['CUTE_DSL_DUMP_DIR']=str(cache)
    os.environ['QUACK_CACHE_DIR']=str(cache/'quack')
    os.environ['TVM_FFI_CACHE_DIR']=str(cache/'tvm')
    os.environ['FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED']='0'
    os.environ['FLASH_ATTENTION_CUTE_DSL_CACHE_DIR']=str(cache/'flash-attention')
    sys.path.insert(0,overlay['overlay']);began=time.monotonic();operation.remaining(deadline,15)
    try:
        interface=importlib.import_module('flash_attn.cute.interface')
        require(Path(interface.__file__).resolve()==Path(overlay['overlay'])/'flash_attn/cute/interface.py',
            'Actual imported interface belongs to pinned namespace')
        binding=config.install(interface,enabled=True)
        require(time.monotonic()-began<=15,'Cold FA4 namespace import15s')
    finally:operation.remaining(deadline,100)
    configured=operation.configure(binding,deadline,enabled=True)
    configured.binding_evidence=binding.configuration_evidence
    configured.import_seconds=time.monotonic()-began
    return configured

after=prior.after.replace("output/'window32k.result.json'","output/'fa4-local32k.result.json'").replace(
    "label='window32k'","label='fa4-local32k'")
edits=[(before,after if before==prior.old.before else replacement,1) for before,replacement in prior.edits]
edits=[(before,replacement.replace(
    'Actual current32K local same-input native/windowNone/windowS1 completeVJP; failed-pilot provenance and absolute accuracy holds retained',
    'GPU0 actualSM120 current32212 local native/FA4 complete FW/dQ/dK/dV and FP32 reference; no training or timing promotion'),count)
    for before,replacement,count in edits]
source=inspect.getsource(prior.old.old.run)
for before,replacement,count in edits:source=source.replace(before,replacement,count)
edits += [("plan['GPU_UUIDs'][2]","plan['GPU_UUIDs'][0]",source.count("plan['GPU_UUIDs'][2]")),
    ('physical_gpu=2','physical_gpu=0',1),('SM=[8,9]','SM=[12,0]',1),
    ('torch.cuda.get_device_capability(0) == (8,9)','torch.cuda.get_device_capability(0) == (12,0)',1),
    ("signal.alarm(EXECUTION['worker_seconds'])","worker_deadline=time.monotonic()+100;signal.alarm(EXECUTION['worker_seconds'])",1),
    ('    torch.cuda.set_device(0)\n','    torch.cuda.set_device(0)\n    operation=resolve_backend(plan,output,worker_deadline)\n',1)]
run=observer.private(prior.old.old.run,None,edits,globals_override=dict(scope,resolve_backend=resolve_backend))
scope['run']=run
main=FunctionType(prior.main.__code__,scope,'main')
if __name__=='__main__':main()
