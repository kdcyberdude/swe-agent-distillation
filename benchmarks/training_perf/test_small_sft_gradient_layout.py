"""Direct provider ownership, full schedule preservation and column GEMM ABI."""
from types import ModuleType, SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import small_sft_gradient_layout as candidate


@pytest.mark.parametrize('arch,heads', [(8,4),(12,1)])
@pytest.mark.parametrize('aligned', (False,True))
def test_direct_providers_independent_without_global_registration(arch, heads, aligned):
    from torch._library.custom_ops import OPDEF_TO_LIB
    proxy = ModuleType('CPU_factory_torch')
    proxy.__dict__.update(vars(torch))
    proxy.cuda = SimpleNamespace(get_device_capability=lambda: (arch,0))
    before = dict(OPDEF_TO_LIB)
    current = candidate.build(proxy, column_output=False)
    baseline_accumulate = current.vjp.__globals__['_accumulate']
    changed = candidate.build(proxy, column_output=True, aligned_output=aligned)
    assert current.vjp is not changed.vjp
    assert current.vjp.__globals__['_accumulate'] is baseline_accumulate
    assert changed.vjp.__globals__['_accumulate'] is candidate.accumulate_column
    assert current.proof['group_heads'] == changed.proof['group_heads'] == heads
    assert current.proof['score_source_sha256'] == changed.proof['score_source_sha256']
    a, b = current.source, changed.source
    old = 'dk=torch.zeros_like(k,dtype=torch.float32,memory_format=torch.contiguous_format)'
    new = 'dk=torch.zeros((group_heads,512,length),device=query.device,dtype=torch.float32).transpose(1,2)'
    if aligned:
        new = 'dk=torch.zeros((group_heads,512,((length+127)//128)*128),device=query.device,dtype=torch.float32).transpose(1,2)[:,:length]'
        b = b.replace(new.replace('dk=', 'dv=', 1), 'dv=torch.zeros_like(dk)', 1)
    assert b.replace(new, old, 1) == a
    assert 'range(0,length,2048)' in a and 'scratch=torch.empty((2,group_heads,2048,length)' in a
    assert all(OPDEF_TO_LIB[k] is v for k,v in before.items()) and OPDEF_TO_LIB.keys() == before.keys()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('leading', (32212,32256))
def test_column_abi_full_dimensions_and_padded_prefix_output(monkeypatch, leading):
    import small_sft_score_attention as base
    seen = []

    def gemm(*args):
        seen.append(args)
        return 0
    monkeypatch.setattr(base, '_cublas', lambda _: SimpleNamespace(cublasGemmStridedBatchedEx=gemm))
    source = torch.zeros((4, 2048, 257), dtype=torch.bfloat16)
    other = torch.zeros((4, 2048, 512), dtype=torch.bfloat16)
    output = torch.zeros((4, 512, leading)).transpose(1,2)[:, :257]
    candidate.accumulate_column(SimpleNamespace(cuda=SimpleNamespace(current_blas_handle=lambda: 73)), output, source, other)
    args = seen[0]
    assert args[:6] == (73,0,1,257,512,2048)
    assert args[6]._obj.value == args[15]._obj.value == 1.
    assert args[7:11] == (source.data_ptr(),14,257,2048*257)
    assert args[11:15] == (other.data_ptr(),14,512,2048*512)
    assert args[16:] == (output.data_ptr(),0,leading,512*leading,4,68,99)


@pytest.mark.parametrize('arch,columns,warps', [(8,64,4),(12,128,8)])
def test_only_packing_depth_changes_in_owned_factory(arch, columns, warps):
    proxy = ModuleType('CPU_packing_torch')
    proxy.__dict__.update(vars(torch))
    proxy.cuda = SimpleNamespace(get_device_capability=lambda: (arch,0))
    current = candidate.build(proxy, column_output=False)
    changed = candidate.build(proxy, column_output=False, pack_depth=64)
    before = f'local_lse.stride(1),64,{columns},32,num_warps={warps},num_stages=2'
    after = f'local_lse.stride(1),64,{columns},64,num_warps={warps},num_stages=2'
    assert changed.source.replace(after,before,1) == current.source
    assert current.proof['score_source_sha256'] == changed.proof['score_source_sha256']
    assert current.vjp.__globals__['_accumulate'].__code__.co_code == changed.vjp.__globals__['_accumulate'].__code__.co_code


@pytest.mark.parametrize('arch', (8,12))
def test_compressible_factory_changes_only_three_allocations(arch):
    class Arena:
        def get(self,*args,**kwargs):
            raise AssertionError('Factory construction must not allocate GPU memory')
    arena = Arena()
    proxy = ModuleType('CPU_compressed_torch')
    proxy.__dict__.update(vars(torch))
    proxy.cuda = SimpleNamespace(get_device_capability=lambda: (arch,0))
    current = candidate.build(proxy,column_output=False)
    changed = candidate.build(proxy,column_output=False,arena=arena)
    text = changed.source
    for old,new in [
        ('scratch=torch.empty((2,group_heads,2048,length),device=query.device,dtype=torch.bfloat16)',
         "scratch=_compressible_arena.get(torch,'scratch',(2,group_heads,2048,length),torch.bfloat16)"),
        ('dk=torch.zeros_like(k,dtype=torch.float32,memory_format=torch.contiguous_format)',
         "dk=_compressible_arena.get(torch,'dk',(group_heads,length,512),torch.float32,zero=True)"),
        ('dv=torch.zeros_like(dk)',
         "dv=_compressible_arena.get(torch,'dv',(group_heads,length,512),torch.float32,zero=True)")]:
        assert text.count(new)==1
        text = text.replace(new,old,1)
    assert text == current.source
    assert changed.vjp.__globals__['_compressible_arena'] is arena
    assert current.vjp.__globals__['_compressible_arena'] is None
    assert current.proof['score_source_sha256'] == changed.proof['score_source_sha256']
    assert current.vjp.__globals__['_accumulate'].__code__.co_code == changed.vjp.__globals__['_accumulate'].__code__.co_code
    assert not torch.cuda.is_initialized()
