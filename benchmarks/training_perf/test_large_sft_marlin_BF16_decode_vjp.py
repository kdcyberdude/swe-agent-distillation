import ast
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from benchmarks.training_perf import large_sft_marlin_BF16_decode_vjp as candidate


def bodies():
    def convert(value,dtype,*,bitcast=False):
        assert dtype==torch.bfloat16 and bitcast
        return value.to(torch.int16).view(torch.bfloat16)
    class Bits:
        def __init__(self,value):self.value=value
        def __or__(self,value):return Bits(self.value|value)
        def to(self,dtype,**kwargs):
            if dtype==torch.uint16:return self
            return convert(self.value,dtype,**kwargs)
    def asm(text,*,constraints,args,dtype,is_pure,pack):
        assert dtype==torch.bfloat16 and is_pure and pack==2
        if len(args)==1:
            assert constraints=='=r,r' and text=='{ .reg .b32 one, bias; mov.b32 one, 0x3f803f80; mov.b32 bias, 0xc308c308; fma.rn.bf16x2 $0, $1, one, bias; }'
            return (args[0].float()-136).bfloat16()
        assert constraints=='=r,r,r' and text=='{ .reg .b32 zero; mov.b32 zero, 0x80008000; fma.rn.bf16x2 $0, $1, $2, zero; }'
        return (args[0].float()*args[1].float()+torch.tensor(-0.,dtype=torch.float32)).bfloat16()
    tl=SimpleNamespace(arange=torch.arange,load=lambda pointer:pointer.data[pointer.offset],
        reshape=torch.reshape,permute=torch.permute,bfloat16=torch.bfloat16,uint16=torch.uint16,inline_asm_elementwise=asm)
    tree=ast.parse(Path(candidate.__file__).read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('_signed','_product','_weight_tile')]
    for node in nodes:
        node.decorator_list=[]
        for arg in node.args.args:arg.annotation=None
    scope=dict(tl=tl);exec(compile(ast.Module(body=nodes,type_ignores=[]),'<actual_packed_BF16_tile_bodies>','exec'),scope)
    signed=scope['_signed'];scope['_signed']=lambda value:signed(Bits(value))
    return scope


def test_every_normal_or_zero_BF16_scale_and_all16_nibbles_preserve_weight_words():
    scope=bodies();bits=torch.arange(65536,dtype=torch.int32)
    scale=bits.to(torch.int16).view(torch.bfloat16)
    normal_or_zero=(((bits>>7)&255)>0)&(((bits>>7)&255)<255)|(bits&32767==0)
    scale=scale[normal_or_zero][None,:]
    nibble=torch.arange(16,dtype=torch.int32)[:,None]
    signed=scope['_signed'](nibble)
    value=scope['_product'](signed,scale)
    expected=((nibble-8).float()*scale.float()).bfloat16()
    assert torch.equal(value.view(torch.int16),expected.view(torch.int16))
    assert torch.signbit(value[8]).equal(torch.signbit(expected[8]))


def test_actual_tile_coordinates_and_group_scales_against_primary_Marlin_packing():
    directory=Path(__file__).parents[1]/'.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils'
    primary=dict(torch=torch,np=np,GPTQ_MARLIN_TILE=16)
    for name,functions in (('marlin_utils_test.py',{'get_weight_perm','marlin_permute_weights'}),
            ('marlin_utils.py',{'get_scale_perms','marlin_permute_scales'})):
        tree=ast.parse((directory/name).read_text())
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in functions],type_ignores=[]),str(directory/name),'exec'),primary)
    class Pointer:
        def __init__(self,data,offset=0):self.data,self.offset=data,offset
        def __add__(self,offset):return Pointer(self.data,self.offset+offset)
    group_n,k=192,256
    unsigned=(torch.arange(group_n)[:,None]*3+torch.arange(k)[None,:]*7)%16
    shuffled=primary['marlin_permute_weights'](unsigned.T.contiguous(),k,group_n,primary['get_weight_perm'](4,False)).flatten()
    packed=(shuffled.reshape(-1,8)<<(torch.arange(8)*4)).sum(1).to(torch.int32)
    scales=(((torch.arange(k//32)[:,None]*37+torch.arange(group_n)[None,:]*13)%229-114)/103).bfloat16()
    stored=primary['marlin_permute_scales'](scales,k,group_n,32).flatten()
    # Scale inversion is independent of the weight-tile permutation.
    from benchmarks.training_perf import large_sft_marlin_weight_decode as decoder
    inverse=torch.tensor(decoder.permutations()[1])
    expected=((unsigned-8).float()*scales.repeat_interleave(32,dim=0).T.float()).bfloat16()
    scope=bodies()
    for first_n in (0,64,128):
        for first_k in (0,128):
            value=scope['_weight_tile'](Pointer(packed),Pointer(stored),Pointer(inverse),first_n,first_k,group_n)
            assert torch.equal(value.view(torch.int16),expected[first_n:first_n+64,first_k:first_k+128].view(torch.int16))


def test_original_dot_order_masks_storage_and_launch_guards_are_inherited():
    assert candidate.matmul.__code__ is candidate.parent.matmul.__code__
    assert candidate._matmul.fn.__code__ is candidate.parent._matmul.fn.__code__
    assert candidate._matmul.fn.__globals__['_weight_tile'] is candidate._weight_tile
    assert candidate.matmul.__globals__['_matmul'] is candidate._matmul
