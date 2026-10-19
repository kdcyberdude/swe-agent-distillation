import ast
from pathlib import Path
from types import SimpleNamespace
import torch

from benchmarks.training_perf import large_sft_weight_lhs_vjp as candidate


def test_actual_transposed_dot_body_matches_independent_FP64_with_slice_strides_and_tails():
    assert candidate.matmul.__code__ is candidate.packed.parent.matmul.__code__
    assert candidate._weight_tile is candidate.packed._weight_tile
    class Pointer:
        def __init__(self,data,offset=0):self.data,self.offset=data,offset
        def __add__(self,offset):return Pointer(self.data,self.offset+offset)
    def load(pointer,mask,other):
        index,mask=torch.broadcast_tensors(pointer.offset,mask)
        value=torch.full(index.shape,other,dtype=pointer.data.dtype)
        assert (index[mask]>=0).all() and (index[mask]<pointer.data.numel()).all()
        value[mask]=pointer.data[index[mask]];return value
    def store(pointer,value,mask):
        index,mask=torch.broadcast_tensors(pointer.offset,mask)
        assert (index[mask]>=0).all() and (index[mask]<pointer.data.numel()).all()
        pointer.data[index[mask]]=value[mask]
    def dot(a,b,accumulator,*,input_precision,out_dtype):
        assert input_precision=='ieee' and out_dtype==torch.float32
        return a.float()@b.float()+accumulator
    def cast(value,dtype,*,fp_downcast_rounding):
        assert fp_downcast_rounding=='rtne';return value.to(dtype)
    program=[0,0];n,k,group_n,offset=128,256,256,64
    weights=((((torch.arange(group_n)[:,None]*13+torch.arange(k)[None,:]*7)%16)-8)*.5).bfloat16()
    tl=SimpleNamespace(program_id=lambda axis:program[axis],arange=torch.arange,zeros=lambda shape,dtype:torch.zeros(shape,dtype=dtype),
        trans=lambda x:x.T,load=load,store=store,dot=dot,cast=cast,float32=torch.float32,bfloat16=torch.bfloat16)
    node=next(n for n in ast.parse(Path(candidate.__file__).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='_matmul')
    node.decorator_list=[]
    for arg in node.args.args:arg.annotation=None
    scope=dict(tl=tl,_weight_tile=lambda Q,S,SP,first_n,first_k,total:weights[first_n:first_n+64,first_k:first_k+128])
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<actual_weight_on_left_MMA_body>','exec'),scope)
    for m in (1,65):
        for stride in (1,2):
            backing=((((torch.arange(m)[:,None]*7+torch.arange(n*stride)[None,:]*3)%7)-3)*.25).bfloat16()
            incoming=backing[:,::stride];output=torch.full((m,k),float('nan'),dtype=torch.bfloat16)
            for mi in range((m+63)//64):
                for ki in range(k//128):
                    program[:]=[mi,ki]
                    scope['_matmul'](Pointer(backing.flatten()),None,None,None,Pointer(output.flatten()),m,n,k,group_n,offset,n*stride,stride)
            expected=(incoming.double()@weights[offset:offset+n].double()).bfloat16()
            assert torch.equal(output.view(torch.int16),expected.view(torch.int16))
