"""Use the exact fixed main-stream reply banks for GPU3 helper B packets.

Echoes exercise larger payloads through the original wire. Native F/B/EOF use
the model client, preserving its two-bank reuse/input-release/stream guards.
"""
from types import FunctionType

try:
    from . import large_sft_twohelper_runtime as model
    from . import large_sft_attention_helper_gpu3_wire as wire
except ImportError:
    import large_sft_twohelper_runtime as model
    import large_sft_attention_helper_gpu3_wire as wire


fixed_submit=FunctionType(model.Client.submit.__code__,{**model.Client.submit.__globals__,'HEADS':wire.HEADS},
    'fixed_submit',model.Client.submit.__defaults__,model.Client.submit.__closure__)
fixed_submit.__kwdefaults__=model.Client.submit.__kwdefaults__


class Client(model.Client,wire.Client):
    def submit(self,op,**kwargs):
        if op in (wire.ECHO,wire.ECHO_PRELOAD):return wire.Client.submit(self,op,**kwargs)
        return fixed_submit(self,op,**kwargs)
