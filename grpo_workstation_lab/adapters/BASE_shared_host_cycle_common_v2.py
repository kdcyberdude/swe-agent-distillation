"""Preserved shared-cycle helpers with the exact private cache identity binding."""
import BASE_shared_host_cycle_common_v1 as _previous_common

globals().update({name: value for name, value in vars(_previous_common).items()
    if not name.startswith('__')})
for _name, _value in tuple(globals().items()):
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(_previous_common):
        _bound = FunctionType(_value.__code__, globals(), _value.__name__,
            _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound

# Star imports excluded this private tuple in V1. Keep the actual original
# objects, so replacement of any cache callback or dictionary is refused.
_ORIGINAL_CACHE_BINDINGS = original._ORIGINAL_CACHE_BINDINGS
_previous_preflight = preflight


def preflight(path):
    result = _previous_preflight(path)
    for name in ('BASE_shared_host_cycle_common_v2.py', 'BASE_shared_host_cycle_worker_v2.py'):
        controls.pinned(LAB / 'adapters' / name, result[0]['source_sha256'])
    return result


# This original header has a private globals dictionary, so the ordinary
# function loop above cannot replace its admission callbacks.
_owned_start = FunctionType(_previous_common._owned_start.__code__,
    {**_previous_common._owned_start.__globals__, 'preflight': preflight,
        'coordinator_owner_gate': coordinator_owner_gate},
    argdefs=_previous_common._owned_start.__defaults__,
    closure=_previous_common._owned_start.__closure__)
