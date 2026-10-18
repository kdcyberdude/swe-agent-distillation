"""Exact activity predicates, owned binding and unchanged full products."""
import inspect
from types import ModuleType, SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import small_sft_score_activity as candidate
from benchmarks.training_perf import small_sft_gradient_layout as original


@pytest.mark.parametrize('arch,heads,columns,warps', [(8,4,64,4),(12,1,128,8)])
def test_private_provider_preserves_math_and_schedule(arch,heads,columns,warps):
    from torch._library.custom_ops import OPDEF_TO_LIB
    proxy = ModuleType('CPU_activity_torch')
    proxy.__dict__.update(vars(torch))
    proxy.cuda = SimpleNamespace(get_device_capability=lambda: (arch,0))
    before = dict(OPDEF_TO_LIB)
    control = original.build(proxy,column_output=False)
    changed = candidate.build(proxy)
    assert changed.proof['group_heads'] == heads
    assert changed.forward.__code__.co_code == control.forward.__code__.co_code
    text = changed.source
    text = text.replace('            active=torch.empty((group_heads,length),device=query.device,dtype=torch.uint8)\n','',1)
    text = text.replace('(og,gg,delta,active,length,','(og,gg,delta,length,',1)
    text = text.replace('delta,p,ds,active,length,','delta,p,ds,length,',1)
    text = text.replace('del dk,dv,delta,active','del dk,dv,delta',1)
    assert text == control.source
    assert f'local_lse.stride(1),64,{columns},32,num_warps={warps},num_stages=2' in text
    pack = changed.vjp.__globals__['SOURCE']
    assert 'dp=tl.dot(g,v,dp)' in pack
    assert pack.index('dp=tl.dot(g,v,dp)') < pack.index('if tl.sum(active')
    assert 'g!=0' not in pack
    delta = inspect.getclosurevars(changed.vjp).nonlocals['parent'].KERNELS
    old_delta = inspect.getclosurevars(control.vjp).nonlocals['parent'].KERNELS
    assert delta.replace('DELTA,ACTIVE,N:','DELTA,N:',1).replace(
        '    tl.store(ACTIVE+h*N+rows,tl.sum((g!=0).to(tl.int32),1)>0,rows<N)\n','',1) == old_delta
    assert OPDEF_TO_LIB.keys() == before.keys() and all(OPDEF_TO_LIB[k] is v for k,v in before.items())
    assert not torch.cuda.is_initialized()
    with pytest.raises(ValueError,match='Exact current'):
        candidate.pack_source(pack)


def test_represented_row_flags_across_feature_blocks_and_tail():
    generator = torch.Generator().manual_seed(19)
    incoming = torch.randn((2,65,512),generator=generator).bfloat16()
    incoming[:,:47] = 0
    incoming[0,64] = 0
    incoming[0,64,511] = torch.finfo(torch.bfloat16).tiny
    incoming[1,48] = -0.
    block_flags = torch.zeros((2,65),dtype=torch.bool)
    for start in range(0,512,32):
        block_flags |= incoming[:,:,start:start+32].ne(0).sum(-1)>0
    flags = (incoming.float().ne(0).sum(-1)>0).to(torch.uint8)
    assert torch.equal(flags.bool(),block_flags)
    assert flags[0,64] == 1 and flags[1,48] == 0
    # Every consumer prefix and ragged tail addresses the same local head/row.
    for start,end in ((0,32),(32,64),(64,65)):
        assert torch.equal(flags[:,start:end].bool(),block_flags[:,start:end])


def test_full_vjp_probe_retains_every_sample_and_caps():
    from benchmarks.training_perf import small_sft_score_activity_probe as probe
    source = inspect.getsource(probe.parent.main)
    changed = probe.rewrite(source)
    assert "('control_before',current),('activity',changed),('control_after',current)" in changed
    assert 'range(7)' in changed and 'relative <= .02' in changed and 'scaled_peak <= .20' in changed
    compile(changed,'probe','exec')
    with pytest.raises(ValueError):
        probe.rewrite(changed)
