"""Only dQ dispatch changes; native products, ownership and backend restoration hold."""
from types import ModuleType, SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import small_sft_dq_lt as candidate


@pytest.mark.parametrize('arch,heads',[(8,4),(12,1)])
@pytest.mark.parametrize('compressed',(False,True))
def test_only_owned_dq_call_changes(arch,heads,compressed):
    from torch._library.custom_ops import OPDEF_TO_LIB
    proxy = ModuleType('CPU_dq_factory')
    proxy.__dict__.update(vars(torch))
    proxy.cuda = SimpleNamespace(get_device_capability=lambda:(arch,0))
    class Arena:
        def get(self,*args,**kwargs):
            raise AssertionError('Factory construction must not allocate')
    arena = Arena() if compressed else None
    registry = dict(OPDEF_TO_LIB)
    control = candidate.parent.build(proxy,column_output=False,arena=arena)
    prior = control.vjp
    changed = candidate.build(proxy,arena=arena)
    assert changed.source.replace('_dq_bmm(torch,ds,k[:,:end])','torch.bmm(ds,k[:,:end])',1)==control.source
    assert changed.vjp is not prior and control.vjp is prior
    assert control.backward.__globals__['_vjp'] is prior
    assert changed.backward.__globals__['_vjp'] is changed.vjp
    assert changed.vjp.__globals__['_dq_bmm'] is candidate.dq_bmm
    assert changed.vjp.__globals__['_accumulate'].__code__.co_code==prior.__globals__['_accumulate'].__code__.co_code
    assert changed.proof['group_heads']==control.proof['group_heads']==heads
    assert changed.proof['score_source_sha256']==control.proof['score_source_sha256']
    assert changed.proof['compressible_memory']==compressed
    assert OPDEF_TO_LIB.keys()==registry.keys() and all(OPDEF_TO_LIB[n] is v for n,v in registry.items())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('failure',('none','preference','operation'))
def test_preference_restored_on_every_exit(failure):
    calls=[]
    state=['original']
    token=object()
    def preference(value=None):
        if value is None:return state[0]
        calls.append(('preference',value))
        state[0]=value
        if value=='cublaslt' and failure=='preference':raise RuntimeError('set failure')
    def bmm(left,right):
        calls.append(('bmm',left,right))
        assert state[0]=='cublaslt'
        if failure=='operation':raise RuntimeError('operation failure')
        return token
    fake=SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(preferred_blas_library=preference)),bmm=bmm)
    if failure=='none':assert candidate.dq_bmm(fake,'left','right') is token
    else:
        with pytest.raises(RuntimeError):candidate.dq_bmm(fake,'left','right')
    assert state==['original'] and calls[0]==('preference','cublaslt') and calls[-1]==('preference','original')
    assert sum(row[0]=='bmm' for row in calls)==(failure!='preference')
