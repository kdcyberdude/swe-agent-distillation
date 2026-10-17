import ast
import inspect
from types import SimpleNamespace

from benchmarks.training_perf import large_sft_pinned_arena_run as worker


def test_only_root_storage_and_restore_helpers_change():
    original = inspect.getsource(worker.parent.boundary.__wrapped__)
    source = worker.transform(original)
    ast.parse(source)
    for before,after in reversed(worker.SEAMS):source = source.replace(after,before,1)
    assert source == original
    assert worker.boundary.__wrapped__.__globals__['ROWS'] is worker.parent.ROWS
    assert worker.boundary.__wrapped__.__globals__['_store'] is worker.store


def test_pool_retires_only_after_all_sixty_descending_restores(monkeypatch):
    class Pool:
        released = False
        def __init__(self,torch):pass
        def store(self,value):return (value,)
        def release(self):self.released = True
    monkeypatch.setattr(worker,'POOLS',{})
    monkeypatch.setattr(worker,'RESTORED',{})
    monkeypatch.setattr(worker.arena,'PinnedArena',Pool)
    monkeypatch.setattr(worker.arena,'load',lambda torch,pieces,device:pieces[0])
    rows = [dict(objective=0,layer=i) for i in range(60)]
    saved = [worker.store(None,i,row) for i,row in enumerate(rows)]
    for layer in reversed(range(60)):
        assert worker.restore(None,saved[layer],'cuda',rows[layer]) == layer
        assert worker.POOLS[0].released == (layer == 0)
