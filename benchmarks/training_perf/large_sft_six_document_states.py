"""Two or three stable decoder contexts for the six-document overlap plan.

One native stage binding follows the active document through existing layer
proxies. Backward documents remain0..5, and only one may be active at a time.
Finished contexts can be recycled while neighbors retain their forward state.
"""
from contextlib import contextmanager
from copy import copy

try:
    from .large_sft_document_stage import Layer
except ImportError:
    from large_sft_document_stage import Layer


class Documents:
    def __init__(self,executions):
        assert len(executions) in (2,3) and len({id(state) for state in executions})==len(executions)
        first=executions[0]
        assert all(type(state) is type(first) and state.torch is first.torch and state.policy is first.policy
            and state.native is first.native for state in executions)
        assert all([layer.index for layer in state.layers]==[layer.index for layer in first.layers] for state in executions)
        for row in zip(*(state.layers for state in executions)):
            assert all(layer.module is row[0].module for layer in row)
            assert len({id(layer.frame) for layer in row})==len(row)
            assert len({id(layer.values) for layer in row})==len(row)
        assert all(len(state.rows)==len(first.rows) and all(len(a)==len(b) and all(p is q for p,q in zip(a,b))
            for a,b in zip(state.rows,first.rows)) for state in executions)
        self.active=[0];self.bound=self.busy=False;self.finished=set();self.visits=list(range(len(executions)))
        self.backward_document=None;self.next_backward_document=0
        self.execution=copy(first)
        self.execution.layers=[Layer(row,self.active) for row in zip(*(state.layers for state in executions))]

    @contextmanager
    def binding(self):
        assert not self.bound and not self.busy and not self.finished and self.next_backward_document==0
        with self.execution.binding():
            self.bound=True
            try:
                yield self
                assert self.next_backward_document==6 and self.backward_document is None,'All six document lifetimes must close'
                assert self.finished==set(range(len(self.visits)))
            finally:self.bound=False

    def call(self,document,phase,*args):
        assert self.bound and not self.busy and document in self.visits
        slot=self.visits.index(document);assert slot not in self.finished
        assert phase in ('forward','begin_backward','backward','finish')
        if phase=='begin_backward':assert self.backward_document is None and document==self.next_backward_document
        if phase in ('backward','finish'):assert self.backward_document==document
        self.active[0]=slot;self.busy=True
        try:
            result=getattr(self.execution,phase)(*args)
            if phase=='begin_backward':self.backward_document=document
            if phase=='finish':
                self.finished.add(slot);self.backward_document=None;self.next_backward_document+=1
            return result
        finally:self.busy=False

    def recycle(self,slot,total,positions,document):
        assert self.bound and not self.busy and slot in self.finished
        assert document in range(6) and document==max(self.visits)+1
        self.active[0]=slot;self.busy=True
        try:
            self.execution.recycle(total,positions,document)
            self.visits[slot]=document;self.finished.remove(slot)
        finally:self.busy=False
