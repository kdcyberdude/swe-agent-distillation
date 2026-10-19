"""The observer forwards original values/errors and records the first counter change."""
from types import SimpleNamespace

import pytest

import small_sft_head_pair_allocator_trace as candidate


def test_counter_probe_preserves_call_value_and_identifies_retry_interval():
    stats = {key:0 for key in ('allocated_bytes.all.current','allocated_bytes.all.peak',
        'reserved_bytes.all.current','reserved_bytes.all.peak','num_alloc_retries','num_ooms')}
    torch = SimpleNamespace(cuda=SimpleNamespace(memory_stats=lambda:stats))
    router = candidate.Router(torch,object(),2)
    value = object()
    def native(actual):
        assert actual is value
        stats['num_alloc_retries'] += 1
        return value
    assert router.wrap('partial_VJP',native)(value) is value
    assert [(row['stage'],row['num_alloc_retries']) for row in router.allocator_trace] == [('before_partial_VJP',0),('after_partial_VJP',1)]
    assert router.forwards == router.backwards == 0 and not router.stack


def test_original_exception_survives_observation_and_scope_uses_same_router_body():
    stats = {key:0 for key in ('allocated_bytes.all.current','allocated_bytes.all.peak',
        'reserved_bytes.all.current','reserved_bytes.all.peak','num_alloc_retries','num_ooms')}
    router = candidate.Router(SimpleNamespace(cuda=SimpleNamespace(memory_stats=lambda:stats)),object(),0)
    def fail():raise ValueError('original VJP error')
    with pytest.raises(ValueError,match='original VJP error'):router.wrap('own_VJP',fail)()
    assert [row['stage'] for row in router.allocator_trace] == ['before_own_VJP','after_own_VJP']
    assert candidate.binding.__wrapped__.__code__ is candidate.parent.binding.__wrapped__.__code__
