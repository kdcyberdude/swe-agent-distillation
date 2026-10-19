from collections import Counter
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_KV_layout_probe as m


def test_balanced_orders_cover_every_layout_in_every_timing_position():
    for rank in range(6):
        order=m.sequence(rank)
        assert Counter(order)==dict.fromkeys(m.LAYOUTS,3)
        for position in range(3):assert set(order[position::3])==set(m.LAYOUTS)
    with pytest.raises(AssertionError):m.sequence(6)


def test_alias_provider_replaces_only_storage_constructor_and_retains_frame_math():
    class Value:
        shape=(1,4,32212,512);device=object()
        def __init__(self):self.fills=[]
        def fill_(self,x):self.fills.append(x)
    k,v=Value(),Value();v.device=k.device
    provider=m.alias_provider((k,v));frame_class=provider.__globals__['attention'].Frame
    assert provider.__code__ is m.high._provider.__code__
    for name in ('forward','begin_backward','backward'):
        assert getattr(frame_class,name) is getattr(m.padded.original,name)
    frame=frame_class(SimpleNamespace(),32212,k.device,object(),object())
    assert frame.k is k and frame.v is v and frame.pending is None
    assert frame.forward_cursor.position==0 and frame.total==32212
    assert len(k.fills)==len(v.fills)==1 and str(k.fills[0])=='nan'
    with pytest.raises(AssertionError):frame_class(SimpleNamespace(),32140,k.device,object(),object())
