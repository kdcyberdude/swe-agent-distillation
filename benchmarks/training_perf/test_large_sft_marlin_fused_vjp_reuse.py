import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.training_perf import large_sft_marlin_fused_vjp_reuse as worker
from benchmarks.training_perf import large_sft_marlin_weight_decode as decoder
from benchmarks.training_perf.test_large_sft_marlin_fused_vjp import fixture


def test_source_inverse_changes_only_tile_geometry_without_new_precision_or_operand_policy():
    changed=worker.source()
    for before,after in reversed(worker.LOWERINGS):changed=changed.replace(after,before,1)
    assert changed==Path(worker.parent.__file__).read_text()
    assert 'tl.zeros((128,64),tl.float32)' in worker.source()
    assert 'for tile in range(N//64)' in worker.source()


def test_actual_two_group_tile_matches_primary_packing_scales_and_bf16_words():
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
    tl=SimpleNamespace(arange=torch.arange,load=lambda p:p.data[p.offset],reshape=torch.reshape,
        permute=torch.permute,cast=cast,float32=torch.float32,bfloat16=torch.bfloat16)
    node=ast.parse(inspect.getsource(worker._weight_tile.fn)).body[0];node.decorator_list=[]
    for arg in node.args.args:arg.annotation=None
    scope=dict(tl=tl)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<actual_reuse_tile_CPU>','exec'),scope)
    group_n,k=192,256
    words=(torch.arange(group_n)[:,None]*3+torch.arange(k)[None,:]*7)%16
    shuffled=primary['marlin_permute_weights'](words.T.contiguous(),k,group_n,primary['get_weight_perm'](4,False)).flatten()
    packed=(shuffled.reshape(-1,8)<<(torch.arange(8)*4)).sum(1).to(torch.int32)
    scales=(((torch.arange(k//32)[:,None]*37+torch.arange(group_n)[None,:]*13)%229+1)/103).bfloat16()
    stored=primary['marlin_permute_scales'](scales,k,group_n,32).flatten();inverse=torch.tensor(decoder.permutations()[1])
    expected=((words-8).float()*scales.repeat_interleave(32,dim=0).T.float()).bfloat16()
    for first_n in (0,64,128):
        for first_k in (0,64,128,192):
            actual=scope['_weight_tile'](Pointer(packed),Pointer(stored),Pointer(inverse),first_n,first_k,group_n)
            assert torch.equal(actual.view(torch.int16),expected[first_n:first_n+64,first_k:first_k+64].view(torch.int16))


@pytest.mark.parametrize('rows,expected',((468,(4,2)),(1024,(8,2))))
def test_reuse_launch_keeps_only_output_allocation_with_changed_grid(rows,expected,monkeypatch):
    values=fixture();values['incoming'].shape=(rows,64);allocated=[];launched=[];output=object()
    monkeypatch.setattr(torch,'empty',lambda shape,**kwargs:allocated.append((shape,kwargs)) or output)
    class Kernel:
        def __getitem__(self,grid):return lambda *args,**kwargs:launched.append((grid,args,kwargs))
    monkeypatch.setitem(worker.matmul.__globals__,'_matmul',Kernel())
    assert worker.matmul(**values) is output
    assert allocated==[((rows,128),dict(dtype=torch.bfloat16,device=torch.device('cuda',3)))]
    assert launched[0][0]==expected
    assert launched[0][2]==dict(num_warps=4,num_stages=2,enable_fp_fusion=False,enable_reflect_ftz=False)
