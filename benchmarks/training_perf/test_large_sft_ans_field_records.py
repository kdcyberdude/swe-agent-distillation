import pytest
from types import SimpleNamespace

from benchmarks.training_perf.large_sft_ans_field_records import Backend, layout


def test_field_layout_keeps_natural_counts_and_aligned_independent_streams():
    result = layout(397, [3,17,1])
    assert [field['offset'] for field in result['fields']] == [0,16,48]
    assert result['bytes'] == 64
    assert [field['values'] for field in result['fields']] == [397*21504,397*21504,397*5376]
    for args in ((0,[1,1,1]),(1025,[1,1,1]),(397,[1,0,1]),(397,[1,1])):
        with pytest.raises(AssertionError):
            layout(*args)


def test_pending_owners_are_retired_only_after_ready_or_bounded_backpressure():
    class Event:
        def __init__(self, ready): self.ready,self.waited = ready,False
        def query(self): return self.ready
        def synchronize(self): self.waited = True; self.ready = True

    backend = Backend({})
    first, second = Event(False), Event(False)
    owner = object()
    backend.pending = [(first,owner),(second,owner)]
    backend.service()
    assert first.waited and not second.waited
    assert backend.pending == [(second,owner)] and backend.backpressure_waits == 1
    backend.service()
    assert backend.pending == [(second,owner)] and not second.waited
    second.ready = True
    backend.service()
    assert not backend.pending and backend.retired_owners == 2


def test_close_releases_the_last_native_parent_before_checking_allocator_bytes():
    proof = dict(restored=False,live_requested_bytes=16)

    class Event:
        ready = False
        def synchronize(self): self.ready = True

    class Owner:
        def __init__(self, event): self.event = event
        def __del__(self):
            assert self.event.ready
            proof['live_requested_bytes'] -= 8

    backend = Backend({})
    backend.codec = object()
    backend.identity = {}
    backend.allocation_proof = proof
    backend.allocation_context = SimpleNamespace(__exit__=lambda *_:proof.update(restored=True))
    events = [Event(),Event()]
    backend.pending = [(event,Owner(event)) for event in events]
    result = backend.close()
    assert result['all_owners_closed'] and backend.retired_owners == 2
    assert result['native_device_allocator'] == dict(restored=True,live_requested_bytes=0)
