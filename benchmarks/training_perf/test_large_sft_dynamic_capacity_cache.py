from types import SimpleNamespace

from benchmarks.training_perf import large_sft_dynamic_capacity_cache as m
from benchmarks.training_perf import large_sft_dynamic_capacity_stage as stage
from benchmarks.training_perf import test_large_sft_bounded_MLP_cache as original


def test_original_lifecycle_and_actual_stage_constructor_change_only_codec_binding():
    for name in ('begin','decode_record'):
        new=getattr(m.Cache,name);old=getattr(m.parent.Cache,name)
        assert new.__code__ is old.__code__ and new.__closure__==old.__closure__
        assert new.__globals__['bounded'] is m.bounded
    assert m.Cache.finish is m.parent.Cache.finish and m.Cache.take is m.parent.Cache.take
    assert stage.LocalLayer.__init__.__code__ is stage.parent.LocalLayer.__init__.__code__
    assert stage.LocalLayer.__init__.__globals__['cache'].Cache is m.Cache
    assert stage.Stage.__init__.__code__ is stage.parent.Stage.__init__.__code__
    assert stage.Stage.__init__.__globals__['local'].LocalLayer is stage.LocalLayer
    for name in ('reset','recycle','finish'):assert getattr(stage.Stage,name) is getattr(stage.parent.Stage,name)


def test_only_native_warm_visits_prepare_kernels_and_measured_visits_keep_capacity_and_one_check(monkeypatch):
    calls=original.setup(monkeypatch)
    monkeypatch.setattr(m.bounded,'Group',original.m.bounded.Group)
    monkeypatch.setattr(m.bounded,'decode',original.m.bounded.decode)
    prepared=[];monkeypatch.setattr(m.bounded,'prepare',lambda torch,value,packed,capacity:prepared.append((value.numel(),capacity)))
    loaded=[];monkeypatch.setattr(m,'load_handles',lambda torch:loaded.append(True))
    torch=object();pool=SimpleNamespace(lossless_capacities={});contexts=[]
    for doc in range(3):
        cache=object.__new__(m.Cache);cache.pool=pool;cache.document=doc;cache.torch=torch;cache.device=object()
        cache.group=None;cache.compressed_GPU_MLP=True;contexts.append(cache)
    lengths=(32140,32101,32212,32142,32078,32157)
    for attempt in range(2):
        for doc,total in enumerate(lengths):
            cache=contexts[doc%3];cache.document=doc;cache.begin(total);rows=original.encode_all(cache,total)
            for packed,metadata in reversed(rows):cache.decode_record(torch,packed,metadata)
            cache.finish()
            assert cache.group is None and cache.codec_proof['overflow_checks']==attempt
    assert len(prepared)==len(loaded)==192 and calls.count('check')==6
    assert len({n for n,_ in prepared})==7 and calls.count('bounded_decode')==192 and calls.count('native_decode')==192


def test_lazy_binary_handles_are_loaded_once_without_launching_any_kernel(monkeypatch):
    calls=[]
    class Kernel:
        module=function=None
        @property
        def run(self):
            calls.append('load');self.module=object();self.function=object()
            def launch(*args):raise AssertionError('Warm-up must not launch a pack kernel')
            return launch
    first,second=Kernel(),Kernel();cache={0:first,1:second}
    torch=SimpleNamespace(cuda=SimpleNamespace(current_device=lambda:5))
    monkeypatch.setattr(m.bounded,'kernels',lambda:SimpleNamespace(pack=SimpleNamespace(device_caches={5:(cache,)})))
    assert m.loaded_handles(torch)==0
    m.load_handles(torch);m.load_handles(torch)
    assert calls==['load','load'] and m.loaded_handles(torch)==2
