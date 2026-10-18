"""Same guarded retirement prototype with an explicitly qualified v3 decoder.

An ancestor's source pin cannot qualify its cost: require the actual tested
decoder identity. Reuse the unchanged raw/prepared lifecycle and VJP code.
"""
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_marlin_resident_cache as parent
    from . import large_sft_marlin_weight_decode_v3 as decoder
except ImportError:
    import large_sft_marlin_resident_cache as parent
    import large_sft_marlin_weight_decode_v3 as decoder


def with_decoder(function):
    return FunctionType(function.__code__,{**function.__globals__,'decoder':decoder},
        function.__name__,function.__defaults__,function.__closure__)


class Cache(parent.Cache):
    __init__=with_decoder(parent.Cache.__init__)
    decode=with_decoder(parent.Cache.decode)


original=parent.binding.__wrapped__
core_binding=contextmanager(FunctionType(original.__code__,{**original.__globals__,'decoder':decoder,'Cache':Cache},
    original.__name__,original.__defaults__,original.__closure__))


def validate_operation(operation):
    assert parent.vjp.base.sha(operation['path'])==operation['sha256']
    proof=parent.vjp.base.read(operation['path']);tested=proof['tested_decoder_source']
    assert Path(tested['path']).resolve()==Path(decoder.__file__).resolve(),'Cost proof tested a different decoder'
    assert parent.vjp.base.sha(tested['path'])==tested['sha256']==parent.vjp.base.sha(decoder.__file__)
    assert proof['native_CUDA_repack_and_BF16_word_semantics_passed'] and proof['all_decode_cost_gates_passed']
    return proof


@contextmanager
def binding(policy,owner,layers,cap_bytes,*,rank,operation):
    validate_operation(operation)
    with core_binding(policy,owner,layers,cap_bytes,rank=rank,operation=operation) as cache:yield cache
