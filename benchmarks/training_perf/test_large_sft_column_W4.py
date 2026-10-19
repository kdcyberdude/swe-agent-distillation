import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_column_W4 as candidate


class Pointer:
    def __init__(self,data,offset=0):self.data,self.offset=data,offset
    def __add__(self,offset):return Pointer(self.data,self.offset+offset)


def actual_CPU_bodies(program):
    def store(pointer,value):pointer.data[pointer.offset]=value
    def cast(value,dtype,*,fp_downcast_rounding):
        assert fp_downcast_rounding=='rtne';return value.to(dtype)
    tl=SimpleNamespace(program_id=lambda axis:program[axis],arange=torch.arange,
        load=lambda pointer:pointer.data[pointer.offset],store=store,trans=lambda x:x.T,
        reshape=torch.reshape,sum=lambda x,axis:x.sum(axis).to(torch.int32),cast=cast,
        float32=torch.float32,bfloat16=torch.bfloat16)
    tree=ast.parse(Path(candidate.__file__).read_text())
    bodies=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('_pack','_weights','_decode')]
    for node in bodies:
        node.decorator_list=[]
        for arg in node.args.args:arg.annotation=None
    scope=dict(tl=tl)
    exec(compile(ast.Module(body=bodies,type_ignores=[]),'<actual_column_W4_integer_and_weight_bodies>','exec'),scope)
    return scope


def test_actual_pack_and_decoder_bodies_preserve_each_coordinate_and_group_scale():
    for n,k in ((128,64),(256,192)):
        unsigned=(torch.arange(n)[:,None]*7+torch.arange(k)[None,:]*3)%16
        # Independent raw K-packed and expected N-packed layouts.
        raw=(unsigned.reshape(n,k//8,8)<<(torch.arange(8)*4)).sum(2).to(torch.int32)
        expected=(unsigned.T.reshape(k,n//8,8)<<(torch.arange(8)*4)).sum(2).to(torch.int32)
        packed=torch.zeros_like(expected);program=[0,0];body=actual_CPU_bodies(program)
        for ki in range(k//32):
            for ni in range(n//64):program[:]=[ki,ni];body['_pack'](Pointer(raw.flatten()),Pointer(packed.flatten()),n,k)
        assert torch.equal(packed,expected)
        scales=(((torch.arange(n)[:,None]*13+torch.arange(k//32)[None,:]*23)%97-48)/31).bfloat16()
        represented=((unsigned-8).float()*scales.float().repeat_interleave(32,dim=1)).bfloat16()
        actual=torch.empty((n,k),dtype=torch.bfloat16);transposed=scales.T.contiguous()
        for ni in range(n//64):
            for ki in range(k//32):
                program[:]=[ni,ki]
                body['_decode'](Pointer(packed.flatten()),Pointer(transposed.flatten()),Pointer(actual.flatten()),n,k)
        assert torch.equal(actual.view(torch.int16),represented.view(torch.int16))


def test_actual_weight_body_preserves_bf16_rounding_at_scale_and_nibble_extremes():
    n,k=128,64;body=actual_CPU_bodies([0,0])
    # All signed nibble values, BF16 subnormals, rounding ties and finite exponents.
    bits=torch.tensor([0,1,127,128,129,0x2001,0x3801,0x3f81,0x4001,0x6001,0x7c01,0x8001,0x8081,0xb801,0xbf81,0xfc01],dtype=torch.int32).to(torch.int16)
    scales=bits.view(torch.bfloat16).repeat_interleave(8).reshape(1,n).repeat(2,1)
    unsigned=(torch.arange(k)[:,None]+torch.arange(n)[None,:])%16
    packed=(unsigned.reshape(k,n//8,8)<<(torch.arange(8)*4)).sum(2).to(torch.int32)
    actual=body['_weights'](Pointer(packed.flatten()),Pointer(scales.flatten()),n,torch.arange(n),torch.arange(k))
    expected=((unsigned-8).float()*scales.repeat_interleave(32,0).float()).bfloat16()
    assert torch.equal(actual.view(torch.int16),expected.view(torch.int16))


def test_invalid_operands_are_rejected_before_allocation(monkeypatch):
    raw=torch.zeros((128,8),dtype=torch.int32);scales=torch.ones((128,2),dtype=torch.bfloat16)
    monkeypatch.setattr(torch,'empty',lambda *a,**k:pytest.fail('Invalid input allocated output'))
    with pytest.raises(AssertionError):candidate.pack(raw,scales)
    with pytest.raises(AssertionError):candidate.check(raw,scales)
    with pytest.raises(AssertionError):candidate.matmul(None,None,None,tile=(256,256,128))
