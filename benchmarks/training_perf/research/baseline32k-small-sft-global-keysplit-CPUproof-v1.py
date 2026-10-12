"""Actual factory/primitive argument and bias-layout scalar checks; no Torch."""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace as S

operation=__import__('baseline32k-small-sft-global-keysplit-operation-v1')
HERE=Path(__file__).resolve().parent


def prove():
    if os.sched_getaffinity(0)!={43} or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('CPU43/no visible GPUs only')
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(30)
    began=time.monotonic();checks=[]
    def check(value,label):
        if not value:raise AssertionError(label)
        checks.append(label)
    class Tensor:
        dtype='BF16';is_cuda=True;device='cuda:0';requires_grad=False
        def __init__(self,shape,strides=None):
            self.shape=tuple(shape);self.ndim=len(shape)
            stride=1;dense=[]
            for size in reversed(shape):dense.append(stride);stride*=size
            self.strides=tuple(strides) if strides is not None else tuple(reversed(dense))
        def stride(self,index=None):return self.strides if index is None else self.strides[index]
        def __getitem__(self,key):
            shape=list(self.shape);shape[-1]=key[-1].stop
            return Tensor(shape,self.strides)
        def expand(self,*shape):
            return Tensor(shape,[0 if old==1 and new!=1 else stride for old,new,stride in zip(self.shape,shape,self.strides)])
    calls=[]
    def pad(value,amount):
        calls.append(('pad',amount));shape=list(value.shape);shape[-1]+=amount[-1]
        return Tensor(shape)
    def forward(*args,**kwargs):
        calls.append(('forward',args,kwargs));return ('out','lse','seed','offset',8166,8166)
    def backward(*args,**kwargs):
        calls.append(('backward',args,kwargs));return ('dq','dk','dv','unused_bias_gradient')
    fake=S(bfloat16='BF16',autograd=S(Function=object,function=S(once_differentiable=lambda f:f)),
        ops=S(aten=S(_efficient_attention_forward=forward,_efficient_attention_backward=backward)),
        nn=S(functional=S(pad=pad)))
    q=Tensor((1,8,8166,512));k=Tensor((1,1,8166,512));v=Tensor(k.shape);mask=Tensor((1,1,8166,8166))
    operation.validate_operands(fake,q,k,v,mask)
    check(True,'Actual represented-input geometry guard accepts pinned global shape')
    bias=operation.prepare_bias(fake,mask,q,k)
    check(calls==[('pad',(0,2))] and bias.shape==(1,8,8166,8166)
        and bias.stride()==(8166*8168,0,8168,1),'Actual stock bias pad2/slice/head-expand layout')
    calls.clear();aligned=Tensor(mask.shape,(8166*8168,8166*8168,8168,1))
    operation.prepare_bias(fake,aligned,q,k)
    check(not calls,'Already aligned stock bias receives no additional pad')
    for split in (None,8,16):
        attention=operation.create(fake,num_splits_key=split,enabled=True)
        primitive=next(cell.cell_contents for cell in attention.__closure__ if isinstance(cell.cell_contents,type))
        ctx=S(needs_input_grad=(True,False,True,False))
        ctx.save_for_backward=lambda *args:setattr(ctx,'saved_tensors',args)
        calls.clear();inputs=('queryBTHD','keyBTHD','valueBTHD',bias)
        check(primitive.forward(ctx,*inputs)=='out','Actual primitive original output returned unchanged '+str(split))
        record=calls[0]
        check(record[1]==(*inputs,None,None,None,None,0.,0,True)
            and record[2]==dict(scale=1.,window_size=None),'Actual native low-level FW args/bias/causal-mode '+str(split))
        check(primitive.backward(ctx,'same_incoming')==('dq',None,'dv',None),
            'Actual first-order returned gradient needs flags/bias None '+str(split))
        record=calls[1]
        check(record[1]==('same_incoming',*inputs,'out',None,None,8166,8166,'lse',0.,'seed','offset',0,False)
            and record[2]==dict(scale=1.,num_splits_key=split,window_size=None,shared_storage_dqdkdv=False),
            'Actual VJP incoming/output/LSE/Philox identity; only split differs '+str(split))
    for split in (4,32):
        try:operation.create(fake,num_splits_key=split,enabled=True)
        except ValueError:check(True,'Undeclared split rejected '+str(split))
        else:raise AssertionError('Undeclared split accepted')
    try:operation.run(None,None,None,None,None,None)
    except ValueError:check(True,'Default-off run stops before framework or operands')
    else:raise AssertionError('Default-off run accepted')
    strict=S(are_deterministic_algorithms_enabled=lambda:True)
    try:operation.run(strict,None,None,None,None,None,enabled=True)
    except ValueError:check(True,'StrictTrue rejected before importing framework/any native operation')
    else:raise AssertionError('StrictTrue cohort accepted')
    check(not any(name in sys.modules for name in ('torch','numpy','triton','transformers','pynvml')),
        'No framework/GPU/payload/authority imports or calls')
    source=HERE/'baseline32k-small-sft-global-keysplit-operation-v1.py'
    return dict(schema='small_global_keysplit_scalar_CPUproof_v1',passed=True,checks=checks,
        seconds=time.monotonic()-began,CPU=43,memory_limit_bytes=512*2**20,framework_imports=0,GPU_calls=0,
        payload_reads=False,authority_calls=0,actual_factory_primitive_calls_exercised_with_scalar_facades=True,
        CUDA_ABI_or_tensor_math_checked=False,HF_expand_autograd_sum_runtime_checked=False,
        paired_timing_or_memory_qualified=False,numerical_qualified=False,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (source,Path(__file__).resolve())})


if __name__=='__main__':
    report=prove();path=HERE/'baseline32k-small-sft-global-keysplit-CPUproof-v1.json'
    with path.open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(passed=True,checks=len(report['checks']),seconds=report['seconds'],path=str(path))))
