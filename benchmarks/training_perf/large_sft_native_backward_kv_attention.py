"""Compose the independently byte-screened backward packing and KV epilogue."""
from types import FunctionType

try:
    from . import large_sft_native_backward_pack_attention as packing
    from . import large_sft_native_kv_attention as kv
except ImportError:
    import large_sft_native_backward_pack_attention as packing
    import large_sft_native_kv_attention as kv

LENGTHS = packing.LENGTHS
source = FunctionType(kv.source.__code__,{**vars(kv),'parent':packing},'source')
compute = FunctionType(kv.compute.__code__,{**vars(kv),'parent':packing,'source':source},'compute')


def create(torch,*,enabled=False):
    parent = packing.parent
    factory = FunctionType(parent.create.__code__,{**vars(parent),'compute':compute},'create')
    factory.__kwdefaults__ = parent.create.__kwdefaults__
    core = factory(torch,enabled=enabled)
    core.candidate_arithmetic += '; exactnative globalbackwardsoftmax/dualpacking and screenedtransposedKVbeta1 K2048 epilogue; partialtailsfallback'
    return core
