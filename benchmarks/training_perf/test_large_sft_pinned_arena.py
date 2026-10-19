from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_pinned_arena as arena


class Tensor:
    dtype = 'u8'
    is_cuda = True
    def __init__(self,data):self.data = memoryview(data)
    def numel(self):return len(self.data)
    def is_contiguous(self):return True
    def __getitem__(self,key):return Tensor(self.data[key])
    def copy_(self,other,**kwargs):self.data[:] = other.data


def test_distinct_payloads_cross_slabs_and_survive_release_in_reverse_order(monkeypatch):
    monkeypatch.setattr(arena,'SLAB_BYTES',32)
    torch = SimpleNamespace(uint8='u8',empty=lambda size,**kwargs:Tensor(bytearray(size)))
    pool = arena.PinnedArena(torch)
    values = [bytes(range(25)),bytes(range(40,80)),bytes(range(90,111))]
    saved = [pool.store(Tensor(bytearray(v))) for v in values]
    assert pool.report()['slab_allocation_bytes'] == 96
    assert pool.report()['stored_bytes'] == 86
    pool.release()
    for pieces,expected in reversed(list(zip(saved,values))):
        assert bytes(arena.load(torch,pieces,'cuda').data) == expected
    with pytest.raises(AssertionError):pool.store(Tensor(bytearray(1)))
