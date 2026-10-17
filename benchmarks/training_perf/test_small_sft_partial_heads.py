"""Head/remainder coverage, original arithmetic and independent provider owners."""
from types import ModuleType, SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import small_sft_partial_heads as partial


@pytest.mark.parametrize('arch,group',[(8,4),(12,1)])
@pytest.mark.parametrize('heads',(1,7))
@pytest.mark.parametrize('compressed',(False,True))
def test_partial_group_coverage_and_source_math(arch,group,heads,compressed):
    proxy = ModuleType('partial_head_CPU_torch');proxy.__dict__.update(vars(torch))
    proxy.cuda = SimpleNamespace(get_device_capability=lambda:(arch,0))
    arena = object() if compressed else None
    base = partial.current.build(proxy,column_output=False,arena=arena)
    changed = partial.build(proxy,heads=heads,arena=arena)
    assert base.proof['score_source_sha256']==changed.proof['score_source_sha256']
    assert changed.vjp.__globals__['_accumulate'].__code__.co_code==base.vjp.__globals__['_accumulate'].__code__.co_code
    assert changed.proof['global_registration'] is False
    assert changed.vjp.__globals__['group_heads']==min(group,heads)
    covered = [i for start in range(0,heads,group) for i in range(start,min(start+group,heads))]
    assert covered == list(range(heads))
    restored = changed.source
    if compressed:
        for name in ('dk','dv'):
            before = f"{name}=_compressible_arena.get(torch,'{name}',(group_heads,length,512),torch.float32,zero=True)[:batch_heads]"
            after = f"{name}=_compressible_arena.get(torch,'{name}',(batch_heads,length,512),torch.float32,zero=True)"
            assert restored.count(before)==1
            restored = restored.replace(before,after,1)
        assert changed.vjp.__globals__['_compressible_arena'] is arena
    restored = restored.replace('batch_heads','group_heads')
    restored = restored.replace('            group_heads=min(group_heads,head_count-head)\n','',1)
    restored = restored.replace('range(0,head_count,group_heads)','range(0,8,group_heads)',1)
    restored = restored.replace(f'\n        head_count={heads}\n        assert query.shape[2]==head_count','',1)
    assert restored == base.source
    # The contraction source is untouched; only the contiguous output row
    # stride becomes H*512, including all ragged final token rows.
    stream = partial.current.load(partial.current.HERE/'research/small_sft50_bf16_stream_forward.py','head_test_stream')
    restored_primal = changed.primal_source.replace(',H:tl.constexpr):','):',1).replace('rows[:,None]*(H*512)','rows[:,None]*(8*512)',1)
    assert restored_primal == stream.SOURCE
    for tokens in (1,65,32212):
        spans = [(row*heads+head)*512 for row in (0,tokens-1) for head in range(heads)]
        assert len(set(spans))==len(spans) if tokens>1 else len(set(spans))==heads
        assert max(spans)+512==tokens*heads*512
    assert not torch.cuda.is_initialized()
