"""The compressed variant changes only one FP32 workspace allocation."""
from types import ModuleType,SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import small_sft_full_dp_compressed as candidate


@pytest.mark.parametrize('arch',(8,12))
def test_only_one_owned_allocation_changes(arch):
    from torch._library.custom_ops import OPDEF_TO_LIB
    class Arena:
        def get(self,*args,**kwargs):raise AssertionError('No construction allocation')
    arena = Arena()
    proxy = ModuleType('CPU_compressed_full_dp_torch')
    proxy.__dict__.update(vars(torch))
    proxy.cuda = SimpleNamespace(get_device_capability=lambda:(arch,0))
    registry = dict(OPDEF_TO_LIB)
    ordinary = candidate.current.build(proxy,arena=arena)
    changed = candidate.build(proxy,arena=arena)
    before = 'dp_workspace=torch.empty((group_heads,2048,length),device=query.device,dtype=torch.float32)'
    after = "dp_workspace=_compressible_arena.get(torch,'DP',(group_heads,2048,length),torch.float32)"
    assert ordinary.source.count(before)==1 and changed.source==ordinary.source.replace(before,after,1)
    assert changed.vjp.__globals__['_compressible_arena'] is arena
    assert changed.vjp.__globals__['_full_dp'] is ordinary.vjp.__globals__['_full_dp']
    assert changed.vjp.__globals__['SOURCE']==ordinary.vjp.__globals__['SOURCE']
    assert changed.proof['group_heads']==ordinary.proof['group_heads']==(4 if arch==8 else 1)
    assert OPDEF_TO_LIB.keys()==registry.keys() and all(OPDEF_TO_LIB[k] is v for k,v in registry.items())
    assert not torch.cuda.is_initialized()


def test_requires_owned_arena():
    with pytest.raises(ValueError,match='arena'):
        candidate.build(None)
