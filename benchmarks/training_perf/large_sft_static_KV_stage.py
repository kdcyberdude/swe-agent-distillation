"""Global decoder with shared host slots and fixed physical K/V page aliases.

The retained three-document schedule owns the page map. Full controls keep
independent single-product math; each live document retains its own statistics
and FP32 derivatives. GPU decoder qualification is required before model use.
"""
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_shared_global_stage as parent
    from . import large_sft_static_KV_frame as attention
except ImportError:
    import large_sft_shared_global_stage as parent
    import large_sft_static_KV_frame as attention

packing=parent.packing
local=parent.local

_original=parent.GlobalLayer.__init__
_initialize=FunctionType(_original.__code__,{**_original.__globals__,'attention':attention},
    '__init__',_original.__defaults__,_original.__closure__)
_initialize.__kwdefaults__=_original.__kwdefaults__


class GlobalLayer(parent.GlobalLayer):
    def __init__(self,*args,pools,KV_pools,mapping,document,GPU_MLP=False):
        torch,index=args[0],args[2]
        if index not in KV_pools:KV_pools[index]=attention.Site(torch,mapping)
        self.alias_site=KV_pools[index];self.alias_document=document
        _initialize(self,*args,pools=pools,document=document,GPU_MLP=GPU_MLP)


_global=SimpleNamespace(**{**vars(packing.global_layer),'provider':attention.provider})
_fast=SimpleNamespace(**{**vars(packing.parent.stage.fast),'global_layer':_global})
_original_frames=local.parent.parent.reset_frames
_reset_frames=FunctionType(_original_frames.__code__,{**_original_frames.__globals__,'fast':_fast},'reset')
_original_reset=local.parent.Stage.reset
_reset=FunctionType(_original_reset.__code__,{**_original_reset.__globals__,'reset_frames':_reset_frames},
    'reset',_original_reset.__defaults__,_original_reset.__closure__)


class Stage(parent.Stage):
    reset=_reset

    def __init__(self,*args,pools,KV_pools,mapping,document,GPU_MLP=(),verify_native_base=True):
        def layer(*values,**kwargs):
            return GlobalLayer(*values,KV_pools=KV_pools,mapping=mapping,**kwargs)
        original=parent.Stage.__init__
        initialize=FunctionType(original.__code__,{**original.__globals__,'GlobalLayer':layer},
            '__init__',original.__defaults__,original.__closure__)
        initialize.__kwdefaults__=original.__kwdefaults__
        initialize(self,*args,pools=pools,document=document,GPU_MLP=GPU_MLP,verify_native_base=verify_native_base)

    def recycle(self,total,positions,document):
        assert all(layer.values.closed and not layer.values.leases for layer in self.layers)
        for layer in self.layers:
            layer.frame.release_alias_views()
            # The new frame must select the new document's virtual address.
            layer.alias_document=document;layer.values.document=document
        self.reset(total,positions)
