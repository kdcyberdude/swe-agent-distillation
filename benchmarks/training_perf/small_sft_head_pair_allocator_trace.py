"""Local allocator counters at attention boundaries; diagnostic timing only."""
from contextlib import contextmanager
from types import FunctionType, SimpleNamespace

import small_sft_head_pair_backward_model as parent


class Router(parent.Router):
    def __init__(self,*args):
        super().__init__(*args)
        self.allocator_trace = []

    def sample(self,stage):
        stats = self.torch.cuda.memory_stats()
        self.allocator_trace.append(dict(stage=stage,forwards=self.forwards,backwards=self.backwards,
            contexts=len(self.stack),**{key:stats[key] for key in
                ('allocated_bytes.all.current','allocated_bytes.all.peak','reserved_bytes.all.current',
                 'reserved_bytes.all.peak','num_alloc_retries','num_ooms')}))

    def wrap(self,stage,function):
        def run(*args):
            self.sample('before_'+stage)
            try:return function(*args)
            finally:self.sample('after_'+stage)
        return run

    def initialize(self,length):
        self.sample('before_transport_initialization')
        super().initialize(length)
        self.sample('after_transport_initialization')
        self.bodies[parent.BACKWARD] = self.wrap('own_VJP',self.bodies[parent.BACKWARD])
        self.partial = SimpleNamespace(**{**vars(self.partial),'backward':self.wrap('partial_VJP',self.partial.backward)})

    def forward(self,q,k,v):
        self.sample('before_global_forward')
        try:return super().forward(q,k,v)
        finally:self.sample('after_global_forward')

    def backward(self,incoming,q,k,v,y,lse):
        self.sample('before_global_backward')
        try:return super().backward(incoming,q,k,v,y,lse)
        finally:self.sample('after_global_backward')

    def close(self):
        self.sample('before_transport_close')
        try:return super().close()
        finally:self.sample('after_transport_close')

    def receipt(self):
        return dict(**super().receipt(),allocator_trace=self.allocator_trace,diagnostic_timing=True)


binding = contextmanager(FunctionType(parent.binding.__wrapped__.__code__,{**vars(parent),'Router':Router}))
