"""Use byte-screened native probability parts in the cached global decoder.

Only token-forward probability storage/packing changes. Original full control,
query256 contractions, immutable statistics and persistent-PDS VJP remain.
The decoder still requires its own full output/input/LoRA-gradient byte proof.
"""
import inspect
from types import FunctionType

try:
    from . import large_sft_token_pipeline_layers as parent
    from . import large_sft_global_token_forward as native_pack
except ImportError:
    import large_sft_token_pipeline_layers as parent
    import large_sft_global_token_forward as native_pack

global_layer=parent.stage.fast.global_layer


def provider_source():
    assert native_pack.parent is global_layer.current.backward
    return parent.stage.fast.local.attention.replace(inspect.getsource(global_layer.provider),[
        ('native_step=attention.compile_step(current.backward.source(),',
         'native_step=attention.compile_step(_native_pack.source(),',1),
        ('high,low,p,statistics=exporter.pack(logits,start,length,True)',
         'high,low,p,statistics=exporter.pack(logits,start,length,False)',1),
    ])


_scope={**vars(global_layer),'_native_pack':native_pack}
exec(compile(provider_source(),__file__+':native_forward_parts','exec'),_scope)
provider=_scope['provider']
_original=parent.GlobalLayer.__init__
_initialize=FunctionType(_original.__code__,{**_original.__globals__,'_global_provider':provider},
    _original.__name__,_original.__defaults__,_original.__closure__)
_initialize.__kwdefaults__=_original.__kwdefaults__


class GlobalLayer(parent.GlobalLayer):
    __init__=_initialize


LocalLayer=parent.LocalLayer
