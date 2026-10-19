import gc
import inspect
from types import SimpleNamespace
import weakref

import pytest

from benchmarks.training_perf import large_sft_local_range_binding as worker


@pytest.fixture
def frame(monkeypatch):
    original=lambda *args:None
    class Frame:
        def __init__(self,operation=original):
            self.forward_operation=operation;self.forward_cursor=worker.ring.parent.Cursor(32212)
    monkeypatch.setattr(worker.ring,'Frame',Frame)
    return Frame,original


def test_binding_restores_live_frames_without_retaining_retired_frames(frame,monkeypatch):
    Frame,original=frame;initialize=Frame.__init__
    monkeypatch.setattr(worker.candidate,'forward',lambda *args,**kwargs:'range')
    with worker.binding() as proof:
        retired=Frame();witness=weakref.ref(retired)
        assert retired.forward_operation(None)=='range'
        del retired;gc.collect();assert witness() is None
        live=Frame()
    assert Frame.__init__ is initialize and live.forward_operation is original
    assert proof==dict(created=2,restored_live_frames=1,restored=True,failed=False)


def test_reset_carries_the_original_callback_without_retaining_old_frames(frame):
    Frame,original=frame
    with worker.binding() as proof:
        old=Frame();witness=weakref.ref(old)
        live=Frame(old.forward_operation)
        del old;gc.collect();assert witness() is None
        assert live.forward_operation is not original
    assert live.forward_operation is original
    assert proof['created']==2 and proof['restored_live_frames']==1


def test_failed_scope_restores_callbacks_without_hiding_original_error(frame):
    Frame,original=frame;initialize=Frame.__init__
    with pytest.raises(RuntimeError,match='original failure'):
        with worker.binding() as proof:
            live=Frame();raise RuntimeError('original failure')
    assert live.forward_operation is original and Frame.__init__ is initialize
    assert proof['failed'] and proof['restored'] and not worker.BOUND


@pytest.mark.parametrize('pending',[False,True])
def test_successful_scope_rejects_an_unfinished_forward_cursor(frame,pending):
    Frame,original=frame
    with pytest.raises(AssertionError):
        with worker.binding() as proof:
            live=Frame();live.forward_cursor.begin(0,1024)
            if not pending:live.forward_cursor.complete()
    assert live.forward_operation is original and proof['restored'] and proof['failed']


def test_full_reference_preserves_native_compute_closure_backward_and_global(monkeypatch):
    compute=lambda *args:'native';vjp=object()
    def native(torch,*,enabled=False):
        def forward(*args):return compute(*args)
        return SimpleNamespace(forward=forward,vjp=vjp)
    monkeypatch.setattr(worker.ring.parent.current,'create',native)
    monkeypatch.setattr(worker.reference,'create',lambda *args,**kwargs:SimpleNamespace(forward=lambda *args:'centered'))
    with worker.reference_controls() as proof:
        core=worker.ring.parent.current.create(None,enabled=True)
        assert inspect.getclosurevars(core.forward).nonlocals['compute'] is compute
        assert core.forward(None,None,None,1024)=='centered'
        assert core.forward(None,None,None,None)=='native' and core.vjp is vjp
    assert core.forward(None,None,None,1024)=='native'
    assert worker.ring.parent.current.create is native and proof==dict(created=1,restored_cores=1,restored=True)
