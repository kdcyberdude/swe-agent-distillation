"""Original direct records with allocator ownership restricted to this backend.

The original operation proof covered logical devices3/0. A distributed rank
on device1/2 also needs its own callback owner; never open another rank's
device scope. Pack/encode/decode and all current-device/stream guards stay.
"""
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_ans_gate_up_direct_records as parent
except ImportError:
    import large_sft_ans_gate_up_direct_records as parent

allocation=parent.Original.initialize.__globals__['allocation']


def current_binding(torch,nvcomp,original_devices):
    assert original_devices==[3,0]
    device=torch.cuda.current_device()
    assert type(device) is int and 0<=device<6
    return allocation.binding(torch,nvcomp,[device])


original=parent.Original.initialize
initialize=FunctionType(original.__code__,{**original.__globals__,
    'allocation':SimpleNamespace(binding=current_binding)},original.__name__,original.__defaults__,original.__closure__)


class Backend(parent.Backend):
    initialize=initialize

    def close(self):return {**super().close(),'native_allocator_device_policy':'backend_current_device_only'}
