from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_backward_weight_residency as worker
from benchmarks.training_perf.test_large_sft_marlin_resident_cache import RawOwner,Tensor,spec


@pytest.fixture
def setup(monkeypatch):
    owner=RawOwner();owner.torch.bfloat16='2';owner.ready=True
    owner.torch.cuda.current_stream=lambda _:SimpleNamespace(cuda_stream=owner.stream_id,synchronize=owner.join,query=lambda:owner.ready)
    calls=[]
    monkeypatch.setattr(worker.parent.decoder,'tables',lambda torch,device:(Tensor((1024,),4,device),Tensor((64,),4,device)))
    def decode(*args,**kwargs):
        calls.append(kwargs)
        return Tensor((kwargs['n'],kwargs['k']),2,owner.device)
    monkeypatch.setattr(worker.parent.decoder,'decode',decode)
    def make():
        cache=worker.Cache(owner,[0],6912,3,selected_stems=['q'],resident_cap_bytes=8192)
        owner.native._native_prepared=cache
        return cache
    return owner,make,calls


def test_retains_selected_exact_decoder_object_and_leaves_other_stems_native(setup):
    owner,make,calls=setup;cache=make()
    weight=cache.decode(spec())
    assert cache.decode(spec()) is weight and len(calls)==1
    first=cache.decode(spec('k'));second=cache.decode(spec('k'))
    assert first is not second and len(calls)==3
    assert owner.loads==2 and owner.raw_bytes==0 and not owner.raw_items
    assert cache.resident_hits==1 and cache.resident_misses==1 and cache.resident_bytes==8192


@pytest.mark.parametrize('fault',['decoded','prepared','indices','generation','stream','checkpoint_shape'])
def test_resident_hits_keep_native_and_readonly_guards(setup,fault):
    owner,make,_=setup;cache=make();weight=cache.decode(spec())
    if fault=='decoded':weight._version+=1
    elif fault=='prepared':next(iter(cache.values.values()))[0][0]._version+=1
    elif fault=='indices':cache.indices[0]._version+=1
    elif fault=='generation':owner.generation+=1
    elif fault=='stream':owner.stream_id+=1
    else:owner.shapes['immutable','k']=(128,64)
    with pytest.raises(AssertionError):cache.decode(spec())


def test_invalid_payload_cap_rejects_before_any_GPU_allocation(setup,monkeypatch):
    owner,_,calls=setup
    def forbidden(*args):raise RuntimeError('GPU allocation must not run')
    monkeypatch.setattr(worker.parent.decoder,'tables',forbidden)
    with pytest.raises(AssertionError,match='byte cap'):
        worker.Cache(owner,[0],6912,3,selected_stems=['q'],resident_cap_bytes=8191)
    assert owner.loads==0 and not calls


def prepare_binding(monkeypatch):
    base=worker.parent.parent
    data={'operation':dict(native_CUDA_repack_and_BF16_word_semantics_passed=True,all_decode_cost_gates_passed=True,
        job=dict(path='job',sha256='sha')),'job':dict(source_sha256={worker.parent.decoder.__file__:'sha'})}
    monkeypatch.setattr(base.vjp.base,'sha',lambda _: 'sha')
    monkeypatch.setattr(base.vjp.base,'read',lambda path:data[path])
    monkeypatch.setattr(worker.parent,'validate_operation',lambda operation:None)
    class Function:
        backward=staticmethod(lambda *args:None)
    original=Function.__dict__['backward'];changed=staticmethod(lambda *args:None)
    monkeypatch.setattr(base,'replacement',lambda policy,cache:(Function,original,changed))
    return Function,original,changed


def test_close_keeps_decoded_storage_through_original_final_join(setup,monkeypatch):
    owner,_,_=setup;function,original,_=prepare_binding(monkeypatch);old=owner.native._native_prepared
    with worker.binding(None,owner,[0],6912,rank=3,operation=dict(path='operation',sha256='sha'),
        selected_stems=['q'],resident_cap_bytes=8192) as cache:
        cache.decode(spec())
        original_join=owner.join
        def joined():
            assert cache.resident_bytes==8192 and cache.resident and cache.values
            original_join()
        owner.join=joined
    assert cache.closed and not cache.resident and not cache.resident_bytes and not cache.values
    assert cache.resident_released_bytes==8192 and owner.joins==[4608,0]
    assert owner.native._native_prepared==old and function.__dict__['backward'] is original


def test_failed_final_join_retains_decoded_prepared_storage_and_hooks(setup,monkeypatch):
    owner,_,_=setup;function,_,changed=prepare_binding(monkeypatch)
    with pytest.raises(RuntimeError,match='join failed'):
        with worker.binding(None,owner,[0],6912,rank=3,operation=dict(path='operation',sha256='sha'),
            selected_stems=['q'],resident_cap_bytes=8192) as cache:
            cache.decode(spec());owner.fail_join=True
    assert cache.failed and not cache.closed and worker.parent.parent.FAILED[-1] is cache
    assert cache.resident and cache.resident_bytes==8192 and cache.values and cache.indices
    assert owner.native._native_prepared is cache and function.__dict__['backward'] is changed
