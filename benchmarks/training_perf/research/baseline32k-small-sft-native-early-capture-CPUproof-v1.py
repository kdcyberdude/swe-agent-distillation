"""Actual source inverses and CPU-only delegation/frontier/resource contracts."""
import argparse
import ast
import builtins
from datetime import datetime,timezone
import inspect
from pathlib import Path
import sys
import time
from types import SimpleNamespace
worker=__import__('baseline32k-small-sft-native-early-capture-worker-v1')
controller=__import__('baseline32k-small-sft-native-early-capture-controller-v1')
checks=[]
def check(value,name):worker.require(value,name);checks.append(name)

class Registry:
    def __init__(self,original):self._local_mapping={};self.original=original
    def __getitem__(self,key):return self._local_mapping.get(key,self.original)
    def __setitem__(self,key,value):self._local_mapping[key]=value
    def __delitem__(self,key):del self._local_mapping[key]

def prove():
    began=time.monotonic()
    source=worker.ROOT/'benchmarks/training_perf/sft.py';tree=ast.parse(source.read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    namespace={'__name__':'original_native_source'}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),namespace)
    native=SimpleNamespace(main=namespace['main']);worker.bind_native(native,object())
    changed=inspect.getsource(namespace['main'])
    for old,new,count in worker.NATIVE_EDITS:changed=changed.replace(old,new)
    check(native.main.sft600_source_inverse_verified,'Actual native main whole-source inverse')
    check(changed.index('_sft600.finish(')<changed.index('p.grad.mul_(')<changed.index('optimizer.step()'),
        'Joined diagnostic frontier precedes every clip/Adam')
    check('p.copy_(initial)' not in changed and 'optimizer = torch.optim.AdamW' in changed,
        'No reset copy; original optimizer is constructed but never stepped')
    # Execute the actual native CLI through the first framework-import boundary, with RAM paths only.
    class Boundary(Exception):pass
    touched=[]
    class RAMPath:
        def __init__(self,value):self.value=value
        def mkdir(self,**kwargs):touched.append((self.value,kwargs))
    def blocked_import(name,*args,**kwargs):
        if name=='torch':raise Boundary()
        return builtins.__import__(name,*args,**kwargs)
    native.main.__globals__.update(argparse=argparse,Path=RAMPath,datetime=datetime,timezone=timezone,
        sha=lambda path:'CPU_boundary_only',__file__=str(source),
        __builtins__=dict(vars(builtins),__import__=blocked_import))
    # Python fixes a function's builtins mapping at creation, so compile its exact transformed body once more.
    exec(compile(ast.parse(changed),str(source)+':CPU CLI boundary','exec'),native.main.__globals__)
    saved=sys.argv
    try:
        sys.argv=[str(source),'--model','e2b','--inputs','/RAM/inputs','--output','/RAM/output',
            '--repeats','0','--trajectory','--attention','sdpa','--activation-storage','gpu','--checkpoint-cache','none']
        try:native.main.__globals__['main']()
        except Boundary:pass
        else:raise AssertionError('First Torch import boundary was not reached')
        check(touched==[('/RAM/output',dict(parents=True,exist_ok=True))],
            'Actual native parser accepts repeats0/no-profile before first framework import')
    finally:sys.argv=saved
    check(changed.index('loss.backward()')<changed.index('_sft600.finish(')
        and changed.index('Nonfinite adapter gradient')<changed.index('_sft600.finish('),
        'Original full backward and all100 finite checks precede stop')
    check(worker.run.sft600_source_inverse_verified and controller.main.sft600_source_inverse_verified,
        'Actual inherited worker/controller complete inverses')
    check(worker.run.__globals__['guard'] is worker.guard and controller.main.__globals__['WORKER']==worker.ENTRY,
        'Actual controller/worker namespace routes')
    check(all(getattr(worker.guard,name).__globals__['ENTRY']==worker.ENTRY
        and getattr(worker.guard,name).__globals__['AP']==worker.AP
        for name in ('rank_leases','queue_sources','review_sources')),'Real inherited source/7-lease child routes')
    check("'--repeats','0'" in worker.EDITS[2][1] and '--profile' not in worker.EDITS[2][1],
        'One native sweep, no profiler or second reset/update')
    check(worker.OPERATION['attention']=='original_sdpa' and worker.OPERATION['deterministic'] is False,
        'Native backend and ordinary False flags')
    for byte_width in (1,4):
        for tokens in (32212,32768):
            rows=worker.binding.mask_rows(tokens,tokens-47,byte_width)
            check(len(rows)<=32 and len(rows)*tokens*byte_width+4096<=2**20,
                'Real row sizing respects1MiB with header: '+str((byte_width,tokens)))
    delegates=[]
    def original(*args,**kwargs):delegates.append((args,kwargs));return ('identical_native_output',None)
    original.__module__='transformers.integrations.sdpa_attention'
    registry=Registry(original)
    producer=lambda *args,**kwargs:'same_native_mask'
    preprocess=lambda *args,**kwargs:('same_native_preprocess',)
    gemma=SimpleNamespace(ALL_ATTENTION_FUNCTIONS=registry,create_sliding_window_causal_mask=producer)
    masking=SimpleNamespace(_preprocess_mask_arguments=preprocess)
    c=worker.binding.Capture(SimpleNamespace(),{},Path('/unused'),2,worker.guard)
    calls=[];c.observe=lambda *args:calls.append(args);c.produced=lambda *args:calls.append(args)
    with c.binding(gemma,masking):
        values=[object() for _ in range(5)]
        result=registry['sdpa'](*values,dropout=0.0,scaling=1.0,is_causal=None,sliding_window=512)
        check(result==('identical_native_output',None) and delegates[0][0]==tuple(values)
            and delegates[0][1]==dict(dropout=0.0,scaling=1.0,is_causal=None,sliding_window=512),
            'Native tuple/tensor arguments/kwargs are delegated unchanged')
        check(gemma.create_sliding_window_causal_mask()== 'same_native_mask','Original mask return unchanged')
    check(registry['sdpa'] is original and not registry._local_mapping
        and gemma.create_sliding_window_causal_mask is producer
        and masking._preprocess_mask_arguments is preprocess,'All owned registry/producer functions restored')
    c=worker.binding.Capture(SimpleNamespace(),{},Path('/unused'),2,worker.guard);c.repetition=0
    # An actual owned callback failure is retained and returns normally, not raised into native backward.
    c.observe(SimpleNamespace(layer_idx=1),None,None,None,None,None,0,1,{})
    check(bool(c.errors) and not c.cpu,'Archive metadata failure is fail-open/retained')
    class Tensor:
        dtype='represented_BF16';device='represented_cuda';requires_grad=True;_version=0;ndim=4
        def __init__(self,shape,bytes=2):self.shape=shape;self.bytes=bytes;self.hook=None
        def stride(self):return (1,1,1,1)
        def numel(self):
            import math
            return math.prod(self.shape)
        def element_size(self):return self.bytes
        def __getitem__(self,slices):return self
        def register_hook(self,hook):self.hook=hook;return SimpleNamespace(remove=lambda:None)
    q,k,y,mask=Tensor((1,8,32212,256)),Tensor((1,1,32212,256)),Tensor((1,32212,8,256)),Tensor((1,1,32212,32212),1)
    c=worker.binding.Capture(SimpleNamespace(),{'operation':worker.OPERATION,'cost':{'fixture_max_bytes':512*2**20}},Path('/unused'),2,worker.guard)
    c.repetition=0;c.initial_sha='same';c.loss_start=32165;c.copy=lambda tensor:'RAM_CPU_value'
    c.observe(SimpleNamespace(layer_idx=1,is_causal=True,sliding_window=512),q,k,k,mask,y,0,1,{})
    check(y.hook is not None and not c.errors,'Actual callback registers one passive native Y hook')
    def failed_copy(tensor):raise OSError('CPU archive unavailable')
    c.copy=failed_copy
    check(y.hook(y) is None and bool(c.errors) and not c.cpu,'Actual incoming hook returnsNone on retained copy failure')
    barriers=[];gather=[]
    def all_gather(rows,row):rows[:]=[dict(row,rank=i) for i in range(6)];gather.append('gather')
    torch=SimpleNamespace(distributed=SimpleNamespace(barrier=lambda:barriers.append('barrier'),all_gather_object=all_gather),
        cuda=SimpleNamespace(synchronize=lambda:barriers.append('fence')))
    c=worker.binding.Capture(torch,{},Path('/unused'),0,worker.guard)
    c.repetition=0;c.initial_sha='same';c.archive_cpu=lambda:barriers.append('archive_after_barrier')
    try:c.finish([None]*100,['p']*100,'grad',1,[1],6,'same','same')
    except worker.binding.CompletedBeforeClip:pass
    else:raise AssertionError('Clean stop missing')
    check(barriers==['barrier','fence','archive_after_barrier','barrier'] and gather==['gather']
        and c.frontier['all6_preclip_frontier_complete'],'Actual finish sequence joins all ranks before clean stop')
    # Exercise the actual controller --run parser/import/admission boundary in RAM; never issue authority.
    saved=sys.argv;namespace=controller.main.__globals__;saved_import=namespace['importlib'];seen=[]
    fake=SimpleNamespace(AP=worker.AP)
    def admission(path):seen.append(path);raise Boundary()
    fake.admission=admission
    namespace['importlib']=SimpleNamespace(util=SimpleNamespace(spec_from_file_location=lambda name,path:
        SimpleNamespace(loader=SimpleNamespace(exec_module=lambda module:None)),module_from_spec=lambda spec:fake))
    try:
        sys.argv=[str(Path(controller.__file__)),'--run','--output','/unused']
        try:controller.main()
        except Boundary:pass
        check(seen==[worker.AP],'Actual public --run reaches new admission before writes/subprocess')
    finally:sys.argv=saved;namespace['importlib']=saved_import
    check(not any(name in sys.modules for name in ('torch','transformers','safetensors','triton','numpy')),
        'No framework/GPU/model/tensor payload loaded')
    paths=[worker.HERE/(worker.PREFIX+name+'-v1.py') for name in ('binding','worker','controller','PREP-build','CPUproof')]
    return dict(passed=True,checks=len(checks),check_names=checks,elapsed_seconds=time.monotonic()-began,
        framework_imports=0,GPU_calls=0,authority_calls=0,tensor_payload_reads=0,
        source_sha256={str(path):worker.sha(path) for path in paths},
        scope='Actual-source inverses/delegation/public child routes plus CPU frontier/row-cap facades. No real CUDA/collective/mask/fixture/cleanup/accuracy evidence.')

if __name__=='__main__':worker.write(worker.HERE/(worker.PREFIX+'CPUproof-v1.json'),prove())
