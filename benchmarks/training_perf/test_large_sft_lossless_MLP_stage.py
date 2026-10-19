import inspect
import textwrap
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_lossless_MLP_stage as candidate


def test_actual_cache_constructor_and_stage_wiring_preserve_raw_host_and_original_math():
    assert candidate.constructor_source().replace(candidate.AFTER,candidate.BEFORE,1)==textwrap.dedent(
        inspect.getsource(candidate.values.Cache.__init__))
    for original,changed in ((candidate.parent.LocalLayer,candidate.LocalLayer),
        (candidate.parent.GlobalLayer,candidate.GlobalLayer)):
        assert changed.__init__.__code__ is original.__init__.__code__
        assert changed.__init__.__globals__['values'].Cache is candidate.Cache
        assert original.__init__.__globals__['values'].Cache is candidate.values.Cache
    assert candidate._initialize_stage.__globals__['LocalLayer'] is candidate.LocalLayer
    assert candidate._initialize_stage.__globals__['GlobalLayer'] is candidate.GlobalLayer
    assert candidate.Stage.reset is candidate.parent.Stage.reset


def fake_cache(monkeypatch,*,enabled=True):
    cache=object.__new__(candidate.Cache)
    cache.torch=torch;cache.compressed_GPU_MLP=enabled;cache.encoded={}
    cache.device='mock device'
    monkeypatch.setattr(torch.cuda,'current_stream',lambda device:'mock compute stream')
    monkeypatch.setattr(torch.Tensor,'record_stream',lambda tensor,stream:None)
    cache.bytes=cache.peak_bytes=cache.encodes=cache.decodes=0
    cache.forward_cursor=SimpleNamespace(failed=False);cache.backward_cursor=SimpleNamespace(failed=False)
    bits=torch.arange(65536,dtype=torch.int32).to(torch.int16).repeat(2)
    fields={};offset=0
    for name,width in candidate.values.FIELDS:
        fields[name]=bits[offset:offset+2*width].view(1,2,width).view(torch.bfloat16);offset+=2*width
    monkeypatch.setattr(candidate.values.Cache,'put',lambda self,start,values:None)
    monkeypatch.setattr(candidate.values.Cache,'take',lambda self,start:
        {name:value for name,value in fields.items() if not enabled or name in ('root','O')})
    monkeypatch.setattr(candidate.codec,'encode',lambda torch,value:
        (value.view(torch.uint8).clone(),dict(shape=value.shape)))
    monkeypatch.setattr(candidate.codec,'decode',lambda torch,packed,metadata:
        packed.view(torch.bfloat16).reshape(metadata['shape']).clone())
    return cache,fields


def test_full_bit_patterns_are_preserved_and_records_release_on_take(monkeypatch):
    cache,fields=fake_cache(monkeypatch);versions={name:value._version for name,value in fields.items()}
    cache.put(0,fields)
    assert cache.encodes==1 and cache.bytes==cache.peak_bytes>0
    with pytest.raises(AssertionError):cache.put(0,fields)
    actual=cache.take(0)
    assert cache.encodes==cache.decodes==1 and not cache.encoded and cache.bytes==0
    assert {name:value._version for name,value in fields.items()}==versions
    for name,value in fields.items():assert torch.equal(actual[name].view(torch.int16),value.view(torch.int16))
    with pytest.raises(AssertionError):cache.take(0)


def test_decode_failure_retains_evidence_and_marks_original_cursor_failed(monkeypatch):
    cache,fields=fake_cache(monkeypatch);cache.put(0,fields)
    def fail(*_args):raise RuntimeError('decode failure')
    monkeypatch.setattr(candidate.codec,'decode',fail)
    with pytest.raises(RuntimeError,match='decode failure'):cache.take(0)
    assert cache.backward_cursor.failed and cache.bytes>0 and len(cache.encoded)==1 and cache.decodes==0


def test_host_MLP_path_never_invokes_codec(monkeypatch):
    cache,fields=fake_cache(monkeypatch,enabled=False)
    def forbidden(*_args):raise AssertionError('host path invoked codec')
    monkeypatch.setattr(candidate.codec,'encode',forbidden);monkeypatch.setattr(candidate.codec,'decode',forbidden)
    cache.put(0,fields);actual=cache.take(0)
    assert all(actual[name] is value for name,value in fields.items())
    assert cache.encodes==cache.decodes==cache.bytes==cache.peak_bytes==0 and not cache.encoded
