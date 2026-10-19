"""Bounded prepared-weight retention for an explicitly owned static stage.

Use the original RawOwner preparation on misses and retain its exact outputs.
All original descriptor, immutable checkpoint and raw tensor checks run on
hits. No change to Marlin, decoding, projections, VJPs or the original cache.
This module has no model or performance admission.
"""
from contextlib import contextmanager

FAILED=[]


def identity(value):
    return (tuple(value.shape),tuple(value.stride()),value.storage_offset(),value.dtype,
        str(value.device),value.data_ptr(),value._version)


class Cache:
    def __init__(self,owner,layers,cap_bytes):
        assert owner.active and type(owner).__name__=='RawOwner'
        assert layers and len(set(layers))==len(layers) and all(i in range(60) for i in layers)
        assert 0<cap_bytes<=4*2**30
        self.owner,self.layers,self.cap=owner,frozenset(layers),cap_bytes
        self.original=owner.native._native_prepared
        assert self.original==owner.prepared
        self.generation=owner.generation;self.values={};self.bytes=0;self.hits=self.misses=0
        self.failed=False;self.closed=False

    def __call__(self,spec,device):
        assert not self.closed and not self.failed and self.owner.generation==self.generation
        self.owner.validate(spec)
        assert spec['layer'] in self.layers and device==self.owner.device
        assert device.index==self.owner.torch.cuda.current_device()
        assert not self.owner.native._CPU_CACHE
        for stem in set(spec['group_stems']):self.owner.raw(spec,stem)
        key=(spec['path'],spec['group_stems'],spec['group_shape'])
        if key in self.values:
            result,stamps=self.values[key]
            assert tuple(identity(x) for x in result)==stamps,'Retained prepared tensor mutated'
            self.hits+=1
            return result
        n,k=spec['group_shape'];expected=n*k*9//16
        assert self.bytes+expected<=self.cap,'Stage prepared-byte cap before allocation'
        result=self.original(spec,device)
        size=sum(x.numel()*x.element_size() for x in result)
        assert size==expected,'Exact native packed/scales byte inventory'
        self.values[key]=result,tuple(identity(x) for x in result)
        self.bytes+=size;self.misses+=1
        return result

    def report(self):
        return dict(layers=sorted(self.layers),cap_bytes=self.cap,prepared_bytes=self.bytes,
            hits=self.hits,misses=self.misses,entries=len(self.values),closed=self.closed,failed=self.failed,
            arithmetic_changed=False)


@contextmanager
def binding(owner,layers,cap_bytes,*,enabled=False):
    assert enabled is True
    cache=Cache(owner,layers,cap_bytes)
    owner.native._native_prepared=cache
    try:yield cache
    except BaseException:
        cache.failed=True;FAILED.append(cache)
        raise
    finally:
        assert owner.native._native_prepared is cache
        if not cache.failed:
            # No asynchronous consumer may outlive this scope's strong refs.
            owner.torch.cuda.current_stream(owner.device).synchronize()
            owner.native._native_prepared=cache.original
            cache.values.clear();cache.bytes=0;cache.closed=True
