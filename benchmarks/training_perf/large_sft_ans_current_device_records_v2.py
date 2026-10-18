"""Current-rank callback scope including the real allocator constructor.

The first attempt stopped at the legacy constructor's3/0 assertion before
encoding. Restrict the constructor to exactly the current device0..5;
inherit its complete allocation/stream/alignment/buffer ownership path.
"""
from contextlib import contextmanager
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_ans_current_device_records as parent
except ImportError:
    import large_sft_ans_current_device_records as parent

allocation=parent.allocation


class Allocator(allocation.Allocator):
    def __init__(self,torch,devices,ledger):
        device=torch.cuda.current_device()
        assert type(device) is int and 0<=device<6 and devices==[device]
        self.torch,self.devices,self.ledger=torch,devices,ledger


original=allocation.binding.__wrapped__
binding=contextmanager(FunctionType(original.__code__,{**original.__globals__,'Allocator':Allocator},
    original.__name__,original.__defaults__,original.__closure__))
original=parent.current_binding
current_binding=FunctionType(original.__code__,{**original.__globals__,'allocation':SimpleNamespace(binding=binding)},
    original.__name__,original.__defaults__,original.__closure__)
original=parent.initialize
initialize=FunctionType(original.__code__,{**original.__globals__,'allocation':SimpleNamespace(binding=current_binding)},
    original.__name__,original.__defaults__,original.__closure__)


class Backend(parent.Backend):
    initialize=initialize

    def close(self):return {**super().close(),'native_allocator_constructor_policy':'single_current_device0to5'}
