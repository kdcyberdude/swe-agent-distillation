import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.training_perf import large_sft_marlin_fused_vjp as worker
from benchmarks.training_perf import large_sft_marlin_weight_decode as decoder


def test_all_four_group_tiles_invert_primary_marlin_packing_at_every_coordinate():
    path=Path(__file__).parents[1]/'.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils/marlin_utils_test.py'
    tree=ast.parse(path.read_text());names={'get_weight_perm','marlin_permute_weights'}
    scope=dict(torch=torch,np=np,GPTQ_MARLIN_TILE=16)
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),str(path),'exec'),scope)
    for group_n in (64,128,192):
        expected=torch.arange(group_n*256).reshape(group_n,256)
        shuffled=scope['marlin_permute_weights'](expected.T.contiguous(),256,group_n,scope['get_weight_perm'](4,False)).flatten()
        for first_n in range(0,group_n,64):
            for first_k in (0,128):
                groups=first_k//32+torch.arange(4)
                words=groups[:,None,None]*2*(group_n*2)+(first_n//64)*128+torch.arange(2)[None,:,None]*(group_n*2)+torch.arange(128)[None,None,:]
                bits=shuffled[words[:,:,:,None]*8+torch.arange(8)[None,None,None,:]]
                restored=bits.reshape(4,*([2]*11)).permute(worker.TILE_AXES).reshape(4,64,32).permute(1,0,2).reshape(64,128)
                assert torch.equal(restored,expected[first_n:first_n+64,first_k:first_k+128])
    tree=ast.parse(Path(worker.__file__).read_text())
    calls=sorted((n for n in ast.walk(tree) if isinstance(n,ast.Call)
        and isinstance(n.func,ast.Attribute) and n.func.attr=='permute'),key=lambda n:(n.lineno,n.col_offset))
    axes=[ast.literal_eval(n.args[1]) for n in calls]
    assert axes==[worker.TILE_AXES,(1,0,2)]


def test_actual_weight_tile_body_preserves_primary_signed_values_scales_and_bf16_words():
    directory=Path(__file__).parents[1]/'.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils'
    primary=dict(torch=torch,np=np,GPTQ_MARLIN_TILE=16)
    for name,functions in (('marlin_utils_test.py',{'get_weight_perm','marlin_permute_weights'}),
            ('marlin_utils.py',{'get_scale_perms','marlin_permute_scales'})):
        tree=ast.parse((directory/name).read_text())
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in functions],type_ignores=[]),str(directory/name),'exec'),primary)
    class Pointer:
        def __init__(self,data,offset=0):self.data,self.offset=data,offset
        def __add__(self,offset):return Pointer(self.data,self.offset+offset)
    def cast(value,dtype,*,fp_downcast_rounding):
        assert fp_downcast_rounding=='rtne'
        return value.to(dtype)
    tl=SimpleNamespace(arange=torch.arange,load=lambda pointer:pointer.data[pointer.offset],
        reshape=torch.reshape,permute=torch.permute,cast=cast,float32=torch.float32,bfloat16=torch.bfloat16)
    tree=ast.parse(Path(worker.__file__).read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_weight_tile')
    node.decorator_list=[]
    for arg in node.args.args:arg.annotation=None
    scope=dict(tl=tl)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<actual_weight_tile_on_CPU>','exec'),scope)
    group_n,k=192,256
    unsigned=(torch.arange(group_n)[:,None]*3+torch.arange(k)[None,:]*7)%16
    shuffled=primary['marlin_permute_weights'](unsigned.T.contiguous(),k,group_n,primary['get_weight_perm'](4,False)).flatten()
    packed=(shuffled.reshape(-1,8)<<(torch.arange(8)*4)).sum(1).to(torch.int32)
    scales=(((torch.arange(k//32)[:,None]*37+torch.arange(group_n)[None,:]*13)%229+1)/103).bfloat16()
    stored_scales=primary['marlin_permute_scales'](scales,k,group_n,32).flatten()
    inverse_scales=torch.tensor(decoder.permutations()[1])
    expected=((unsigned-8).float()*scales.repeat_interleave(32,dim=0).T.float()).bfloat16()
    for first_n in (0,64,128):
        for first_k in (0,128):
            actual=scope['_weight_tile'](Pointer(packed),Pointer(stored_scales),Pointer(inverse_scales),first_n,first_k,group_n)
            assert torch.equal(actual.view(torch.int16),expected[first_n:first_n+64,first_k:first_k+128].view(torch.int16))


def fixture():
    device=torch.device('cuda',3)
    def tensor(dtype,shape):
        return SimpleNamespace(device=device,dtype=dtype,shape=shape,ndim=len(shape),is_cuda=True,
            is_contiguous=lambda:True,stride=lambda:(shape[-1],1))
    return dict(incoming=tensor(torch.bfloat16,(468,64)),packed=tensor(torch.int32,(8,256)),
        scales=tensor(torch.bfloat16,(4,128)),indices=(tensor(torch.int32,(1024,)),tensor(torch.int32,(64,))),
        n=64,k=128,group_n=128,offset=64)


def test_only_output_allocation_and_natural_tail_masked_launch(monkeypatch):
    allocated=[];launched=[];output=object();values=fixture()
    monkeypatch.setattr(torch,'empty',lambda shape,**kwargs:allocated.append((shape,kwargs)) or output)
    class Kernel:
        def __getitem__(self,grid):return lambda *args,**kwargs:launched.append((grid,args,kwargs))
    monkeypatch.setattr(worker,'_matmul',Kernel())
    assert worker.matmul(**values) is output
    assert allocated==[((468,128),dict(dtype=torch.bfloat16,device=torch.device('cuda',3)))]
    grid,args,options=launched[0]
    assert grid==(8,1) and args[:5]==(values['incoming'],values['packed'],values['scales'],values['indices'][1],output)
    assert options==dict(num_warps=4,num_stages=2,enable_fp_fusion=False,enable_reflect_ftz=False)


@pytest.mark.parametrize('field,value',(('n',63),('k',64),('group_n',127),('offset',1),('offset',128)))
def test_unsupported_geometry_rejected_before_allocation(field,value,monkeypatch):
    values=fixture();values[field]=value
    monkeypatch.setattr(torch,'empty',lambda *a,**k:pytest.fail('Invalid geometry allocated GPU memory'))
    with pytest.raises(AssertionError):worker.matmul(**values)


@pytest.mark.parametrize('field,attribute,value',(('incoming','dtype',torch.float32),('incoming','shape',(1025,64)),
    ('packed','device',torch.device('cuda',6)),('scales','dtype',torch.float32),('scales','shape',(3,128))))
def test_original_bf16_operands_storage_and_excluded_gpu_checks(field,attribute,value,monkeypatch):
    values=fixture();setattr(values[field],attribute,value)
    monkeypatch.setattr(torch,'empty',lambda *a,**k:pytest.fail('Invalid operand allocated GPU memory'))
    with pytest.raises(AssertionError):worker.matmul(**values)
