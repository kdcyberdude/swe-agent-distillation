"""Two independent document states behind one unchanged native stage binding.

Stable layer proxies let installed callbacks resolve the active document at
call time. Bound frame methods stay attached to their original layer objects.
Storage is still independent; this establishes neither shared-slot capacity
nor a concurrent GPU executor or performance result.
"""
from contextlib import contextmanager
from copy import copy


class Layer:
    def __init__(self,states,active):
        object.__setattr__(self,'_states',states)
        object.__setattr__(self,'_active',active)

    def __getattr__(self,name):
        return getattr(self._states[self._active[0]],name)

    def __setattr__(self,name,value):
        setattr(self._states[self._active[0]],name,value)


class Stage:
    def __init__(self,executions):
        assert len(executions)==2
        first,second=executions
        assert first is not second and type(first) is type(second)
        assert first.torch is second.torch and first.policy is second.policy and first.native is second.native
        assert [layer.index for layer in first.layers]==[layer.index for layer in second.layers]
        assert all(a.module is b.module for a,b in zip(first.layers,second.layers))
        assert all(a is not b and a.frame is not b.frame and a.values is not b.values
            for a,b in zip(first.layers,second.layers))
        assert len(first.rows)==len(second.rows) and all(len(a)==len(b) and all(p is q for p,q in zip(a,b))
            for a,b in zip(first.rows,second.rows))
        self.active=[0];self.bound=self.busy=False;self.finished=set()
        self.execution=copy(first)
        self.execution.layers=[Layer(states,self.active) for states in zip(first.layers,second.layers)]

    @contextmanager
    def binding(self):
        assert not self.bound and not self.busy and not self.finished
        with self.execution.binding():
            self.bound=True
            try:
                yield self
                assert self.finished=={0,1},'Both document lifetimes must close'
            finally:self.bound=False

    def call(self,document,phase,*args):
        assert self.bound and not self.busy and document in (0,1) and document not in self.finished
        assert phase in ('forward','begin_backward','backward','finish')
        self.active[0]=document;self.busy=True
        try:
            result=getattr(self.execution,phase)(*args)
            if phase=='finish':self.finished.add(document)
            return result
        finally:self.busy=False
