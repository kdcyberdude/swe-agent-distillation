"""New prototype geometry/dispatch proofs only; no CUDA numerical qualification."""
import math
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from benchmarks.training_perf import large_sft_dual_flash_forward as prototype


@pytest.mark.parametrize('length',[1,31,32,33,65,1057,*prototype.LENGTHS])
@pytest.mark.parametrize('window',[None,1024])
def test_tiled_mask_exact_causal_window_and_partial_tail(length,window):
    starts={0,32,64,992,1024,1056,(length-1)//32*32}
    for start in sorted(s for s in starts if s<length):
        tiles=prototype.key_tiles(length,start,window)
        columns=[k for tile in tiles for k in range(tile,tile+prototype.block_n(window)) if k<length]
        assert len(columns)==len(set(columns))
        for query in {start,min(start+prototype.BLOCK_M,length)-1}:
            actual=[k for k in columns if prototype.allowed(query,k,length,window)]
            assert actual==list(range(0 if window is None else max(0,query-1023),query+1))
            assert max(actual)<=query


def test_aligned_wholly_masked_first_tile_can_start_with_zero_mass():
    query,start=1087,1056
    first=next(iter(prototype.key_tiles(1088,start,1024)))
    assert first==0
    assert not any(prototype.allowed(query,k,1088,1024) for k in range(first,first+64))
    # Scalar form of the kernel's guarded online state update.
    old_maximum=next_maximum=-math.inf
    safe_maximum=0 if next_maximum==-math.inf else next_maximum
    alpha=0 if old_maximum==-math.inf else math.exp2(old_maximum-safe_maximum)
    weights=[math.exp2(-math.inf-safe_maximum) for _ in range(64)]
    assert alpha==0 and sum(weights)==0
    assert all(math.isfinite(weight) for weight in weights)
    assert any(prototype.allowed(query,k,1088,1024) for k in range(64,128))


@pytest.mark.parametrize('dimension,kv,groups,window',[(256,16,2,1024),(512,4,8,None)])
def test_forward_dispatch_strides_gqa_and_fixed_launch(monkeypatch,dimension,kv,groups,window):
    from benchmarks.training_perf import large_sft_attention as validation
    length=1057
    class Tensor:
        def __init__(self,shape,strides):
            self.shape=shape;self._strides=strides;self.dtype='bf16';self.device='cuda-fake'
        def stride(self):return self._strides
    def head_major(heads):
        return Tensor((1,heads,length,dimension),(heads*length*dimension,dimension,heads*dimension,1))
    q,k,v=head_major(32),head_major(kv),head_major(kv)
    def validate(qq,kk,vv,*,window):
        assert qq is q and kk is k and vv is v
        return length,dimension,groups
    monkeypatch.setattr(validation,'create',lambda *args,**kwargs:SimpleNamespace(
        validate=validate,flags=lambda:[True,False,False,False,False]))
    calls=[]
    class Kernel:
        def __getitem__(self,grid):
            def call(*args,**kwargs):calls.append((grid,args,kwargs))
            return call
    monkeypatch.setattr(prototype,'bind_kernel',lambda:Kernel())
    setting=SimpleNamespace(fill_uninitialized_memory=True)
    def empty(shape,*,device,dtype):
        assert setting.fill_uninitialized_memory is False
        return Tensor(shape,(length*32*dimension,32*dimension,dimension,1))
    fake=SimpleNamespace(no_grad=nullcontext,empty=empty,utils=SimpleNamespace(deterministic=setting))
    core=prototype.create(fake,enabled=True)
    result=core.forward(q,k,v,window)
    assert result.shape==(1,length,32,dimension)
    grid,args,kwargs=calls[0]
    assert grid==((length+31)//32,32)
    assert args[:4]==(q,k,v,result) and args[4]==length
    assert args[5:8]==q.stride()[1:] and args[8:11]==k.stride()[1:]
    assert args[11:14]==v.stride()[1:] and args[14:17]==result.stride()[1:]
    assert kwargs==dict(D=dimension,G=groups,W=0 if window is None else window,M=32,N=32 if window is None else 64,
                       num_warps=8,num_stages=1,enable_fp_fusion=False,enable_reflect_ftz=False)
    assert setting.fill_uninitialized_memory is True
    assert core.forward_only and not core.numerical_qualified and not core.architecture_compile_verified
    assert not hasattr(core,'vjp')


def test_primary_source_pin_and_license_attribution():
    source=prototype.PRIMARY_SOURCE
    assert source['commit'] in source['tutorial_url'] and source['commit'] in source['license_url']
    assert len(source['tutorial_sha256'])==len(source['license_sha256'])==64
    assert source['license']=='MIT'
    assert 'Copyright 2020-2022 OpenAI' in prototype.LICENSE_NOTICE


def test_explicit_admission_and_query_alignment():
    with pytest.raises(ValueError,match='admission'):prototype.create(None)
    with pytest.raises(ValueError,match='geometry'):prototype.key_tiles(1057,1,1024)
