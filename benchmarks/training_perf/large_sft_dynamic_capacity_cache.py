"""Use runtime escape counts and compile native warm geometries once."""
from types import FunctionType

try:
    from . import large_sft_bounded_MLP_cache as parent
    from . import large_sft_dynamic_capacity_lossless as bounded
except ImportError:
    import large_sft_bounded_MLP_cache as parent
    import large_sft_dynamic_capacity_lossless as bounded


def method(name):
    original=getattr(parent.Cache,name)
    result=FunctionType(original.__code__,{**original.__globals__,'bounded':bounded},
        name,original.__defaults__,original.__closure__)
    result.__kwdefaults__=original.__kwdefaults__
    return result


_encode=method('encode_record')


def load_handles(torch):
    cache=bounded.kernels().pack.device_caches[torch.cuda.current_device()][0]
    for kernel in cache.values():
        if kernel.module is None:assert callable(kernel.run)


def loaded_handles(torch):
    cache=bounded.kernels().pack.device_caches[torch.cuda.current_device()][0]
    return sum(kernel.module is not None and kernel.function is not None for kernel in cache.values())


class Cache(parent.Cache):
    begin=method('begin')
    decode_record=method('decode_record')

    def encode_record(self,torch,value):
        packed,metadata=_encode(self,torch,value)
        if self.learning:
            start=(self.forward_cursor.position-1)//1024*1024
            bounded.prepare(torch,value,packed,self.capacities[start]['capacity'])
            # Pinned Triton loads binary handles lazily through the run property.
            # Access the launcher during native warm-up without invoking it.
            load_handles(torch)
        return packed,metadata

    def report(self):
        report=super().report()
        if not self.compressed_GPU_MLP:return report
        return {**report,'dynamic_capacity_pack_variants':bounded.variants(self.torch),
            'dynamic_capacity_loaded_pack_variants':loaded_handles(self.torch)}
