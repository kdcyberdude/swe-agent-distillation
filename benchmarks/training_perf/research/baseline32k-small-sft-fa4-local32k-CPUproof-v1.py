"""Actual guard/CLI/API and reference-body CPU interfaces; no Torch/FA/CUDA import."""
import __future__
import ast
from contextlib import nullcontext
import copy
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import FunctionType,SimpleNamespace as S

worker=__import__('baseline32k-small-sft-fa4-local32k-worker-v1')
controller=__import__('baseline32k-small-sft-fa4-local32k-controller-v1')
builder=__import__('baseline32k-small-sft-fa4-local32k-PREP-build-v1')

def prove():
    worker.require(os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU43/no CUDA')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));signal.alarm(60)
    began=time.monotonic();checks=[]
    def check(value,label):worker.require(value,label);checks.append(label)
    prep=builder.build();plan=dict(prep,default_off=False,dispatch_allowed=True,
        root_admission=dict(review={},attempt_id='0'*32,admitted=True))
    check(worker.validate_plan(prep,plan) is plan,'Actual new held/admitted guard accepts SM120/GPU0/120s plan in RAM')
    mutations=0
    for field in ('cost','execution','policy','fixture_metadata','FA4_overlay'):
        for name in plan[field]:
            bad=copy.deepcopy(plan);bad[field][name]='MUTATED'
            try:worker.validate_plan(prep,bad)
            except ValueError:mutations+=1
            else:raise AssertionError('Protected new plan mutation accepted')
    check(worker.run.sft600_source_inverse_verified and controller.main.sft600_source_inverse_verified
        and worker.validate_plan.sft600_source_inverse_verified,'Actual source inverses protect guards/controller/worker')
    check(worker.main.__globals__['run'] is worker.run and controller.main.__globals__['worker'] is worker
        and controller.main.__globals__['WORKER']==worker.ENTRY,'Actual new child/private main routes')
    for name in ('admission','queue_sources','identity_gate'):
        check(all(getattr(worker,name).__globals__[key]==getattr(worker,key) for key in ('AP','PREP','ENTRY')),
            'Original7FD route '+name)
    class Boundary(Exception):pass
    called=[];old_argv=sys.argv;old_admission=worker.admission
    try:
        worker.admission=lambda path:called.append(path) or (_ for _ in ()).throw(Boundary())
        sys.argv=[str(Path(controller.__file__).resolve()),'--run','--output','/CPU-only-unpublished']
        try:controller.main()
        except Boundary:pass
        else:raise AssertionError('Actual controller did not reach admission boundary')
    finally:worker.admission=old_admission;sys.argv=old_argv
    check(called==[worker.AP],'Actual public controller argparse executes to exact new AP boundary, no authority')
    interface=Path(worker.read(prep['FA4_overlay']['path'])['overlay'])/'flash_attn/cute/interface.py'
    source=interface.read_text();tree=ast.parse(source)
    selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in
        ('_validate_gather_bwd_kwargs','flash_attn_func')]
    calls=[];output=object();scope=dict(FlashAttnFunc=S(apply=lambda *args:calls.append(args) or (output,None)))
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(interface),'exec',
        flags=__future__.annotations.compiler_flag,dont_inherit=True),scope)
    dtype=object()
    class Tensor:
        def __init__(self,name,shape):self.name,self.shape,self.dtype,self.is_cuda,self.device=name,shape,dtype,True,'same'
        def stride(self,index):return 1
        def transpose(self,a,b):
            shape=list(self.shape);shape[a],shape[b]=shape[b],shape[a];return Tensor(self.name,tuple(shape))
    torch=S(cuda=S(get_device_capability=lambda _: (12,0)),bfloat16=dtype)
    attention=worker.operation.create(torch,S(flash_attn_func=scope['flash_attn_func']),enabled=True)
    q=Tensor('query',(1,8,32212,256));k=Tensor('key',(1,1,32212,256));v=Tensor('value',(1,1,32212,256))
    check(attention(q,k,v) is output,'Actual upstream public tuple-output API executed; adapter returns output identity')
    args=calls[0]
    check([t.shape for t in args[:3]]==[(1,32212,8,256),(1,32212,1,256),(1,32212,1,256)]
        and args[5:11]==(1.,True,(511,0),None,0.,1) and args[12] is False and args[20] is False,
        'Actual upstream autograd.apply receives exact BTHD/GQA8/scale1/causal511-0/no modifiers/ordinaryFalse')
    try:worker.operation.create(S(cuda=S(get_device_capability=lambda _: (8,9))),S(),enabled=True)
    except ValueError:check(True,'Actual SM89 rejects before FA4 BW; no forced arch')
    else:raise AssertionError('SM89 admitted')
    configured=worker.operation.configure(S(),time.monotonic()+100,enabled=True)
    check(configured.run.source_inverse_verified,'Actual operation route/native metric body inverse verified')
    # Execute the production reference body through a deliberately CPU-only NumPy method interface.
    # This validates algebra, overlap and head reduction, not CUDA or actual FP32 GEMM rounding.
    import numpy as np
    class A(np.ndarray):
        @property
        def device(self):return 'CPU-reference-method-interface'
        def float(self):return np.asarray(self,dtype=np.float64).view(A)
        def transpose(self,a,b):return np.swapaxes(np.asarray(self),a,b).view(A)
        def masked_fill(self,mask,value):return np.where(mask,value,np.asarray(self)).view(A)
        def sum(self,dim=None,keepdim=False,**kwargs):return np.asarray(self).sum(axis=dim,keepdims=keepdim).view(A)
    def softmax(value,dim):
        x=np.asarray(value);p=np.exp(x-x.max(axis=dim,keepdims=True));return (p/p.sum(axis=dim,keepdims=True)).view(A)
    numeric=S(float32=np.float64,no_grad=nullcontext,
        empty=lambda shape,**_:np.empty(shape,dtype=np.float64).view(A),
        zeros=lambda shape,**_:np.zeros(shape,dtype=np.float64).view(A),
        arange=lambda a,b,**_:np.arange(a,b).view(A),
        matmul=lambda a,b:np.matmul(np.asarray(a),np.asarray(b)).view(A),softmax=softmax)
    rng=np.random.default_rng(7);T=130
    tensors=[(rng.integers(-4,5,size=shape).astype(np.float64)/32).view(A) for shape in
        ((1,8,T,256),(1,1,T,256),(1,1,T,256),(1,T,8,256))]
    reference=FunctionType(worker.operation.reference.__code__,dict(worker.operation.reference.__globals__,TOKENS=T),'actual_reference_body_CPU')
    result=reference(numeric,*tensors)
    check([result[n].shape for n in ('Y','dQ','dK','dV')]==[(1,T,8,256),(1,8,T,256),(1,1,T,256),(1,1,T,256)],
        'Actual reference body executes complete Y/dQ/dK/dV geometry on CPU numeric interface')
    for number,name,index in ((0,'dQ',(0,2,128,1)),(1,'dK',(0,0,2,1)),(2,'dV',(0,0,2,2))):
        saved=float(tensors[number][index]);eps=1e-5
        tensors[number][index]=saved+eps;plus=float((np.asarray(reference(numeric,*tensors)['Y'])*tensors[3]).sum())
        tensors[number][index]=saved-eps;minus=float((np.asarray(reference(numeric,*tensors)['Y'])*tensors[3]).sum())
        tensors[number][index]=saved;expected=float(result[name][index])
        check(abs((plus-minus)/(2*eps)-expected)<=1e-7+abs(expected)*1e-5,
            'Actual reference analytical '+name+' agrees CPU finite difference including query-tile overlap/GQA8')
    for start in (0,128,512,32128):
        end=min(32212,start+128);left=max(0,start-511)
        for query in (start,end-1):
            for key in (query-512,query-511,query,query+1):
                check(not(key>=0 and key<=query and key>query-512) or left<=key<end,
                    'Exact causal512 local tile union includes every allowed boundary key')
    check(not any(name in sys.modules for name in ('torch','flash_attn','cutlass','triton','transformers','safetensors')),
        'No actual framework/FA/CUDA/model/authority imports or calls')
    return dict(passed=True,checks=checks,protected_mutations=mutations,seconds=time.monotonic()-began,
        CPU=43,CPU_numpy_numeric_interface=True,framework_imports=0,GPU_calls=0,authority_calls=0,
        tensor_payload_reads=0,source_sha256=builder.sources(),actual_GPU_import_compile_or_accuracy=False,
        scope='Actual source/guard/publicCLI/upstream API and analytical reference body through scalar/numeric interfaces. Real SM120/CuTe/FP32 rounding/numerical/overhead qualification remains unknown.')

if __name__=='__main__':
    proof=prove();worker.write(builder.PROOF,proof);prep=builder.build()
    prep['source_proof'][str(builder.PROOF)]=worker.sha(builder.PROOF);worker.write(worker.PREP,prep)
    print(json.dumps(dict(passed=True,checks=len(proof['checks']),mutations=proof['protected_mutations'],seconds=proof['seconds'],
        PREP_sha256=worker.sha(worker.PREP),proof_sha256=worker.sha(builder.PROOF),source_pins=len(prep['source_sha256']))))
