import inspect
import textwrap
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_shared_token_cache as module
from benchmarks.training_perf import large_sft_shared_token_slots as slots


def test_original_host_copy_codec_fields_and_cursor_order_have_exact_source_inverses():
    for name,seams in [('put',module.PUT_SEAMS),('prefetch',module.PREFETCH_SEAMS),('report',module.REPORT_SEAMS)]:
        changed=module.raw_source(name)
        for before,after,count in reversed(seams):
            assert changed.count(after)==count;changed=changed.replace(after,before,count)
        assert changed==textwrap.dedent(inspect.getsource(getattr(module.values.Cache,name)))
    assert module.Cache.put.__globals__['codec'] is module.parent.codec
    assert module.Cache.prefetch.__globals__['unpack'] is module.values.unpack


def test_take_retires_only_after_real_parent_take_and_shared_read_enqueue(monkeypatch):
    raw=torch.zeros(2*16,dtype=torch.bfloat16)
    pool=slots.Slots(slots.independent_views(torch,raw.untyped_storage(),16,2),object())
    lease=pool.acquire(0,0,1024);pool.written(lease,pool.copy_stream)
    cache=object.__new__(module.Cache);cache.pool=pool;cache.leases={0:lease}
    fields=object();calls=[]
    def take(self,start):
        calls.append(start);pool.read_enqueued(lease,pool.copy_stream);return fields
    monkeypatch.setattr(module.parent.Cache,'take',take)
    assert cache.take(0) is fields and calls==[0] and not cache.leases
    assert pool.finish()['all_slots_released']


def test_root_read_uses_natural_record_length_and_checks_owner_and_mutation():
    count=2*1024*10752;raw=torch.zeros(count,dtype=torch.bfloat16)
    pool=slots.Slots(slots.independent_views(torch,raw.untyped_storage(),count//2,2),object())
    lease=pool.acquire(1,31744,468);pool.written(lease,pool.copy_stream)
    cache=object.__new__(module.Cache);cache.pool=pool;cache.leases={31744:lease}
    cache.total=32212;cache.stream=pool.copy_stream;cache.root_reads=0
    source=cache.root_source(31744);assert source.shape==(1,468,5376)
    cache.root_read_enqueued(31744);assert cache.root_reads==1 and pool.owned(lease)['reads']==1
    source.add_(1)
    with pytest.raises(AssertionError,match='mutated'):cache.root_source(31744)
