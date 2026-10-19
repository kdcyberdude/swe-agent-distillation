"""Keep the admitted mixed stage while selecting the runtime-capacity cache."""
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_bounded_mixed_stage as parent
    from . import large_sft_dynamic_capacity_cache as cache
except ImportError:
    import large_sft_bounded_mixed_stage as parent
    import large_sft_dynamic_capacity_cache as cache

_original=parent.LocalLayer.__init__
_cache=SimpleNamespace(**{**vars(_original.__globals__['cache']),'Cache':cache.Cache})
_initialize=FunctionType(_original.__code__,{**_original.__globals__,'cache':_cache},
    _original.__name__,_original.__defaults__,_original.__closure__)
_initialize.__kwdefaults__=_original.__kwdefaults__


class LocalLayer(parent.LocalLayer):
    __init__=_initialize


_original_stage=parent.Stage.__init__
_local=SimpleNamespace(**{**vars(_original_stage.__globals__['local']),'LocalLayer':LocalLayer})
_initialize_stage=FunctionType(_original_stage.__code__,{**_original_stage.__globals__,'local':_local},
    _original_stage.__name__,_original_stage.__defaults__,_original_stage.__closure__)
_initialize_stage.__kwdefaults__=_original_stage.__kwdefaults__


class Stage(parent.Stage):
    __init__=_initialize_stage
