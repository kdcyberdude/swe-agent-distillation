"""Compose compressed MLP storage with the existing native local K/V ring.

Root/O host layout remains unchanged for native-QKV lookahead. Use one shared
policy binding and the existing ring/reset/descriptor guards. Full native
canonical decoder proofs remain mandatory before model admission.
"""
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_KV_lookahead_stage as parent
    from . import large_sft_lossless_MLP_stage as compressed
except ImportError:
    import large_sft_KV_lookahead_stage as parent
    import large_sft_lossless_MLP_stage as compressed

_fields=SimpleNamespace(**{**vars(compressed.values),'Cache':compressed.Cache})
_initialize=FunctionType(parent.lookahead._initialize.__code__,
    {**parent.lookahead._initialize.__globals__,'values':_fields},'__init__')
_initialize.__kwdefaults__=parent.lookahead._initialize.__kwdefaults__
_layer_init=FunctionType(parent.lookahead.Layer.__init__.__code__,
    {**parent.lookahead.Layer.__init__.__globals__,'_initialize':_initialize},'__init__')
_layer_init.__kwdefaults__=parent.lookahead.Layer.__init__.__kwdefaults__


class LocalLayer(parent.lookahead.Layer):
    __init__=_layer_init


_lookahead=SimpleNamespace(**{**vars(parent.lookahead),'Layer':LocalLayer})
_layers=SimpleNamespace(**{**vars(parent.parent),'GlobalLayer':compressed.GlobalLayer})
_stage_init=FunctionType(parent.Stage.__init__.__code__,{**parent.Stage.__init__.__globals__,
    'lookahead':_lookahead,'parent':_layers},'__init__')
_stage_init.__kwdefaults__={**parent.Stage.__init__.__kwdefaults__,'verify_native_base':False}


class Stage(parent.Stage):
    __init__=_stage_init
