import ast
from contextlib import contextmanager
from types import SimpleNamespace

from benchmarks.training_perf import large_sft_lossless_boundary_run as worker


def test_only_checkpoint_save_storage_scope_changes():
    original = 'def checkpoint(torch,weights,start):\n'+worker.BEFORE+'            return start\n'
    changed = worker.transform(original)
    ast.parse(changed)
    assert changed.replace(worker.AFTER,worker.BEFORE,1) == original


def test_unpack_hook_survives_forward_scope_and_checks_each_root(monkeypatch):
    captured = []
    @contextmanager
    def hooks(pack,unpack):
        captured.append((pack,unpack))
        yield
    class Tensor:
        device = SimpleNamespace(type='cuda')
        dtype = 'bf16'
        ndim = 3
        shape = (1,32101,5376)
        _version = 0
        def is_contiguous(self):return True
        def numel(self):return 32101*5376
        def stride(self):return (32101*5376,5376,1)
        def view(self,dtype):return [0,32768,65535]
        def copy_(self,*args,**kwargs):return self
        def to(self,*args,**kwargs):return self
    value = Tensor()
    fake = SimpleNamespace(bfloat16='bf16',int16='i16',equal=lambda a,b:a==b,
        empty_like=lambda *args,**kwargs:Tensor(),
        autograd=SimpleNamespace(graph=SimpleNamespace(saved_tensors_hooks=hooks)))
    monkeypatch.setattr(worker.codec,'encode',lambda torch,tensor:(Tensor(),{'values':tensor.numel()}))
    monkeypatch.setattr(worker.codec,'decode',lambda *args:value)
    monkeypatch.setattr(worker,'ROWS',[])
    with worker.boundary(fake,None,5):saved = captured[0][0](value)
    assert worker.ROWS[0]['unpack_calls'] == 0
    assert captured[0][1](saved) is value
    assert worker.ROWS[0]['pack_calls'] == worker.ROWS[0]['unpack_calls'] == 1
    assert worker.ROWS[0]['roundtrip_checked']
