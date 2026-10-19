"""Own the new schedule and preserve full coverage, products and score arithmetic."""
import inspect
from types import ModuleType,SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import small_sft_query4096 as candidate


@pytest.mark.parametrize('arch',(8,12))
@pytest.mark.parametrize('compressed',(False,True))
def test_bounded_owned_schedule(arch,compressed):
    from torch._library.custom_ops import OPDEF_TO_LIB
    class Arena:
        def get(self,*args,**kwargs):raise AssertionError('No allocation during factory')
    arena = Arena() if compressed else None
    proxy = ModuleType('CPU_query_schedule_torch');proxy.__dict__.update(vars(torch))
    proxy.cuda = SimpleNamespace(get_device_capability=lambda:(arch,0))
    registry = dict(OPDEF_TO_LIB)
    control = candidate.parent.build(proxy,column_output=False,arena=arena)
    changed = candidate.build(proxy,column_output=False,arena=arena)
    assert control.proof['group_heads']==(4 if arch==8 else 1)
    assert changed.proof['group_heads']==(2 if arch==8 else 1)
    assert 'range(0,length,2048)' in control.source
    assert 'range(0,length,4096)' in changed.source and 'min(start+4096,length)' in changed.source
    for expression in ('torch.bmm(ds,k[:,:end])','_accumulate(torch,dk[:,:end],ds,q[:,start:end])',
                       '_accumulate(torch,dv[:,:end],p,g[:,start:end])'):
        assert expression in control.source and expression in changed.source
    assert changed.proof['score_source_sha256']==control.proof['score_source_sha256']
    assert changed.vjp.__globals__['_accumulate'].__code__.co_code==control.vjp.__globals__['_accumulate'].__code__.co_code
    assert inspect.getclosurevars(control.vjp).nonlocals['group_heads']==control.proof['group_heads']
    assert [i for start in range(0,32212,4096) for i in range(start,min(start+4096,32212))]==list(range(32212))
    assert 4096*changed.proof['group_heads']<=2*2048*control.proof['group_heads']
    assert OPDEF_TO_LIB.keys()==registry.keys() and all(OPDEF_TO_LIB[k] is v for k,v in registry.items())
    assert not torch.cuda.is_initialized()


def test_column_rejected():
    with pytest.raises(ValueError,match='row-output'):candidate.build(None,column_output=True)
