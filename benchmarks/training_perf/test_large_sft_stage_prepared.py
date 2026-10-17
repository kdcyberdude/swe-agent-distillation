from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_stage_prepared as candidate


class Tensor:
    shape=(18,);dtype='packed';device='cuda:0';_version=0
    def stride(self):return (1,)
    def storage_offset(self):return 0
    def data_ptr(self):return id(self)
    def numel(self):return 18
    def element_size(self):return 1


class RawOwner:
    def __init__(self):
        self.active=True;self.generation=0;self.device=SimpleNamespace(index=0)
        self.sync=[];self.raw_checks=[];self.preparations=0
        self.torch=SimpleNamespace(cuda=SimpleNamespace(current_device=lambda:0,
            current_stream=lambda _:SimpleNamespace(synchronize=lambda:self.sync.append(True))))
        self.native=SimpleNamespace(_CPU_CACHE={},_native_prepared=self.prepared)
    def validate(self,spec):assert self.active and spec['path']=='immutable'
    def raw(self,spec,stem):self.raw_checks.append((spec['layer'],stem))
    def prepared(self,spec,device):self.preparations+=1;return Tensor(),Tensor()


def spec(layer):return dict(path='immutable',layer=layer,group_stems=(str(layer),),group_shape=(8,8))


def test_static_hits_survive_original_cache_eviction_and_keep_raw_checks():
    owner=RawOwner();old=owner.native._native_prepared
    with candidate.binding(owner,[0,1],72,enabled=True) as cache:
        a=cache(spec(0),owner.device);cache(spec(1),owner.device)
        assert cache(spec(0),owner.device) is a
        assert owner.raw_checks==[(0,'0'),(1,'1'),(0,'0')]
        assert (cache.hits,cache.misses,cache.bytes)==(1,2,72)
    assert cache.closed and not cache.values and owner.sync==[True]
    assert owner.native._native_prepared==old


def test_stage_cap_prevents_preparation_and_mutation_generation_guards():
    owner=RawOwner();cache=candidate.Cache(owner,[0,1],36)
    a=cache(spec(0),owner.device)
    with pytest.raises(AssertionError,match='cap'):cache(spec(1),owner.device)
    assert owner.preparations==1
    a[0]._version+=1
    with pytest.raises(AssertionError,match='mutated'):cache(spec(0),owner.device)
    owner.generation+=1
    with pytest.raises(AssertionError):cache(spec(0),owner.device)


def test_unowned_layer_and_unadmitted_binding_are_rejected():
    owner=RawOwner()
    with pytest.raises(AssertionError):
        with candidate.binding(owner,[0],36):pass
    cache=candidate.Cache(owner,[0],36)
    with pytest.raises(AssertionError):cache(spec(1),owner.device)
    assert not owner.preparations
