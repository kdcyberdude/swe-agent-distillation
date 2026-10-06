"""Same reviewed32 stream scope; exact mixed connection identity, default off."""
from contextlib import contextmanager
from types import FunctionType
import gemma_V8_heterogeneous_stable_streams_v1 as __attention_source
import native_CURRENT_connections_outer_MLP_configuration_v1 as configuration

globals().update({name:value for name,value in vars(__attention_source).items() if not name.startswith('__')})
for _name in ('_require','require_closed'):
    _fn=getattr(__attention_source,_name)
    globals()[_name]=FunctionType(_fn.__code__,globals(),_fn.__name__,_fn.__defaults__,_fn.__closure__)

def selected_stream_count(manifest,admission,identity):
    __attention_source.selected_stream_count(manifest,admission,identity) # Original exact UUID/name/PCI/admission checks.
    configured=configuration.snapshot()
    _require(all(configured[key]==identity[key] for key in ('rank','physical_index','GPU_uuid','pci_bus_id','manifest_sha256')),
        'Authoritative CUDA-to-PCI/NVML identity must match exact pre-Torch rank configuration')
    return 32

_fn=__attention_source.attention_scope.__wrapped__
_scope=FunctionType(_fn.__code__,globals(),_fn.__name__,_fn.__defaults__,_fn.__closure__)
_scope.__kwdefaults__=_fn.__kwdefaults__
_original_scope=contextmanager(_scope)

@contextmanager
def attention_scope(*args,**kwargs):
    with _original_scope(*args,**kwargs) as state:
        if state['enabled']:state['actual_pre_Torch_connections']=configuration.snapshot()
        yield state
