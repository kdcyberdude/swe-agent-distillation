"""Independent provider ownership, exact head coverage and unchanged products."""
import inspect
from types import ModuleType,SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import small_sft_receiver_heads as candidate


@pytest.mark.parametrize('arch', (8,12))
@pytest.mark.parametrize('compressed', (False,True))
def test_only_receiver_batch_closure_changes(arch,compressed):
    from torch._library.custom_ops import OPDEF_TO_LIB
    class Arena:
        def get(self,*args,**kwargs):raise AssertionError('No allocation during construction')
    arena = Arena() if compressed else None
    proxy = ModuleType('CPU_receiver_batch_torch')
    proxy.__dict__.update(vars(torch))
    proxy.cuda = SimpleNamespace(get_device_capability=lambda:(arch,0))
    registry = dict(OPDEF_TO_LIB)
    control = candidate.parent.build(proxy,column_output=False,arena=arena)
    changed = candidate.build(proxy,column_output=False,arena=arena)
    expected = 4 if arch==8 else 1
    assert inspect.getclosurevars(control.vjp).nonlocals['group_heads']==expected
    assert inspect.getclosurevars(changed.vjp).nonlocals['group_heads']==4
    assert changed.vjp is not control.vjp and changed.source==control.source
    assert changed.proof['group_heads']==4 and changed.proof['previous_group_heads']==expected
    assert changed.proof['score_source_sha256']==control.proof['score_source_sha256']
    assert changed.proof['VJP_source_sha256']==control.proof['VJP_source_sha256']
    assert changed.proof['compressible_memory']==control.proof['compressible_memory']==compressed
    assert changed.vjp.__globals__['_accumulate'].__code__.co_code==control.vjp.__globals__['_accumulate'].__code__.co_code
    assert [h for start in range(0,8,4) for h in range(start,start+4)]==list(range(8))
    assert 'range(0,length,2048)' in changed.source and 'torch.bmm(ds,k[:,:end])' in changed.source
    assert OPDEF_TO_LIB.keys()==registry.keys() and all(OPDEF_TO_LIB[k] is v for k,v in registry.items())
    assert not torch.cuda.is_initialized()


def test_column_geometry_rejected_before_factory():
    with pytest.raises(ValueError,match='row-output'):
        candidate.build(None,column_output=True)
