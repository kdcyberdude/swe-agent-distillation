import ast
import inspect
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_bounded_lossless as m


def test_native_integer_kernel_source_inverse_and_no_encode_scalar_read():
    changed=m.source()
    for before,after in reversed(m.SEAMS):changed=changed.replace(after,before,1)
    assert changed==m.native.KERNEL_SOURCE
    ast.parse(m.source())
    assert 'tl.float' not in m.source()
    tree=ast.parse(inspect.getsource(m.Group))
    encode=next(n for n in tree.body[0].body if isinstance(n,ast.FunctionDef) and n.name=='encode')
    assert not any(isinstance(n,ast.Attribute) and n.attr in ('item','cpu','synchronize') for n in ast.walk(encode))


def test_warm_capacity_bounds_and_declared_slack():
    assert m.warm_capacity(0,1000)==64
    assert m.warm_capacity(350000,387072)==353871
    assert m.warm_capacity(999,1000)==1000
    for escaped,blocks in ((-1,128),(129,128),(0,0),(1.0,128)):
        with pytest.raises(AssertionError):m.warm_capacity(escaped,blocks)


@pytest.mark.parametrize('overflow',[0,1])
def test_group_seals_once_and_failed_or_foreign_metadata_cannot_decode(monkeypatch,overflow):
    reads=[];stream=object();device=object()
    torch=SimpleNamespace(int32=object(),cuda=SimpleNamespace(current_stream=lambda d:stream),
        zeros=lambda *a,**k:SimpleNamespace(item=lambda:reads.append(overflow) or overflow))
    group=m.Group(torch,device);meta=dict(group=group);group.records.append(meta)
    calls=[];monkeypatch.setattr(m.native,'decode',lambda *args:calls.append(args) or 'decoded')
    with pytest.raises(AssertionError,match='sealed group'):m.decode(torch,object(),meta)
    if overflow:
        with pytest.raises(RuntimeError,match='capacity exceeded'):group.check()
        assert group.state=='failed'
        with pytest.raises(AssertionError,match='sealed group'):m.decode(torch,object(),meta)
        assert not calls
    else:
        group.check();assert group.state=='passed'
        assert m.decode(torch,object(),meta)=='decoded' and len(calls)==1
        with pytest.raises(AssertionError,match='sealed group'):m.decode(torch,object(),dict(group=group))
    assert reads==[overflow]
    with pytest.raises(AssertionError):group.check()
