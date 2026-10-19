"""Scoped local-forward substitution; native backward and global stay intact."""
from contextlib import contextmanager
import inspect
from weakref import WeakKeyDictionary

try:
    from . import large_sft_local_range_online_forward as candidate
    from . import large_sft_centered_dual_forward as reference
    from . import large_sft_local_KV_ring as ring
except ImportError:
    import large_sft_local_range_online_forward as candidate
    import large_sft_centered_dual_forward as reference
    import large_sft_local_KV_ring as ring

BOUND=False
REFERENCE_BOUND=False


@contextmanager
def binding():
    global BOUND
    assert not BOUND;BOUND=True
    original=ring.Frame.__init__;frames=WeakKeyDictionary();callbacks=WeakKeyDictionary()
    proof=dict(created=0,restored_live_frames=0,restored=False,failed=True)
    def initialize(self,*args,**kwargs):
        original(self,*args,**kwargs)
        previous=self.forward_operation
        if previous in callbacks:previous=callbacks[previous]
        frames[self]=previous
        def forward(*args,**kwargs):return candidate.forward(*args,**kwargs)
        callbacks[forward]=previous
        self.forward_operation=forward;proof['created']+=1
    ring.Frame.__init__=initialize
    try:
        yield proof
        for frame in frames:
            if frame.forward_cursor.calls or frame.forward_cursor.active is not None:frame.forward_cursor.finish()
        proof['failed']=False
    finally:
        assert ring.Frame.__init__ is initialize
        ring.Frame.__init__=original
        for frame,forward in list(frames.items()):
            assert callbacks[frame.forward_operation] is forward
            frame.forward_operation=forward;proof['restored_live_frames']+=1
        BOUND=False;proof['restored']=True


@contextmanager
def reference_controls():
    """Canonical proof only: full centered forward and the original VJP.

Keep the native compute closure used to construct the range frame. Actual
training needs only binding(); it never uses these full-document controls.
"""
    global REFERENCE_BOUND
    assert not REFERENCE_BOUND;REFERENCE_BOUND=True
    module=ring.parent.current;original=module.create
    proof=dict(created=0,restored_cores=0,restored=False);cores=[]
    def create(torch,*,enabled=False):
        core=original(torch,enabled=enabled)
        previous=core.forward;compute=inspect.getclosurevars(previous).nonlocals['compute']
        centered=reference.create(torch,enabled=enabled)
        def forward(q,k,v,window):
            assert callable(compute)
            return centered.forward(q,k,v,window) if window==1024 else previous(q,k,v,window)
        core.forward=forward;cores.append((core,previous,forward));proof['created']+=1
        return core
    module.create=create
    try:yield proof
    finally:
        assert module.create is create
        module.create=original
        for core,previous,forward in cores:
            assert core.forward is forward
            core.forward=previous;proof['restored_cores']+=1
        REFERENCE_BOUND=False;proof['restored']=True
