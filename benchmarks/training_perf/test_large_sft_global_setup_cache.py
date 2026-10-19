import inspect
import marshal
import sys
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_global_setup_cache as candidate
from benchmarks.training_perf import large_sft_global_native_pack_layer as pack


def test_all_measured_source_bytes_and_compiled_code_match_and_restore_after_error():
    modules=candidate.modules();originals=[module.source for module in modules]
    native=candidate.native_module();original_create=native.create
    before,after=candidate.SEAM
    assert candidate.create_source().replace(after,before,1)==inspect.getsource(original_create)
    expected=[source() for source in originals]
    with pytest.raises(RuntimeError,match='retained failure'):
        with candidate.binding() as report:
            for module,text in zip(modules,expected):
                assert module.source()==module.source()==text
                assert marshal.dumps(compile(module.source(),module.__file__,'exec'))==marshal.dumps(compile(text,module.__file__,'exec'))
            raise RuntimeError('retained failure')
    assert report['closed'] and report['immutable_source_and_code_only'] and report['fresh_binding_namespaces']
    assert all(row['misses']==row['entries']==1 and row['hits']>=2 for row in report['modules'])
    assert [module.source for module in modules]==originals
    assert native.create is original_create and not hasattr(native,'_setup_sources')


def provider_fixture(monkeypatch,torch):
    class Backend:
        def __getattr__(self,name):return lambda *args,**kwargs:None
    backend=Backend()
    for name,module in tuple(sys.modules.items()):
        if name.startswith('benchmarks.training_perf.') and callable(getattr(module,'bind',None)):
            monkeypatch.setattr(module,'bind',lambda *args,**kwargs:backend)
    def frame(self,torch,total,device,forward,backward):
        self.total=total;self.forward_operation=forward;self.backward_operation=backward
    monkeypatch.setattr(pack.global_layer.attention.Frame,'__init__',frame)
    monkeypatch.setattr(torch.cuda,'get_device_capability',lambda *args:(8,9))
    monkeypatch.setattr(torch.cuda,'current_device',lambda:2)


@pytest.mark.parametrize('capability',[(8,9),(12,0)])
def test_actual_provider_recreates_namespaces_states_and_natural_length_frames(monkeypatch,capability):
    import torch
    provider_fixture(monkeypatch,torch)
    monkeypatch.setattr(torch.cuda,'get_device_capability',lambda *args:capability)
    assert not torch.cuda.is_initialized()
    layer=SimpleNamespace(index=47,mode='forward')
    _,original=pack.provider(layer,torch,32140,torch.device('cuda',2))
    previous=[]
    with candidate.binding() as report:
        first=candidate.native_module()._setup_sources()
        second=candidate.native_module()._setup_sources()
        assert first[:2]==second[:2] and first[2] is not second[2]
        assert vars(first[2]) is not vars(second[2])
        assert first[2]._bind_kernel.__globals__ is not second[2]._bind_kernel.__globals__
        assert marshal.dumps(first[2]._bind_kernel.__code__)==marshal.dumps(second[2]._bind_kernel.__code__)
        for total in (32140,32101,32212,32142,32078,32157):
            _,frame=pack.provider(layer,torch,total,torch.device('cuda',2))
            assert frame.total==total
            assert all(state.total==total and not state.values and state.context is None for state in layer.statistics)
            assert all(all(state is not old for old in pair) for state in layer.statistics for pair in previous)
            assert frame.forward_operation.__globals__ is not original.forward_operation.__globals__
            assert marshal.dumps(frame.forward_operation.__code__)==marshal.dumps(original.forward_operation.__code__)
            assert marshal.dumps(frame.backward_operation.__code__)==marshal.dumps(original.backward_operation.__code__)
            # The nested Frame method must capture this document's length and
            # stream, even though its generated source text was reused.
            closure=inspect.getclosurevars(type(frame).begin_backward).nonlocals
            assert closure['total']==total and closure['stream'] is layer.statistics[1]
            previous.append(layer.statistics)
    assert report['closed'] and sum(row['hits'] for row in report['modules'])>50
    assert report['upstream_sources']['misses']==report['upstream_sources']['entries']==1
    assert report['upstream_sources']['hits']>=len(previous)
    assert 0<report['compiled_code']['entries']<=report['compiled_code']['max_entries']==128
    assert report['compiled_code']['hits']>0
    assert not torch.cuda.is_initialized()


def test_cached_compile_preserves_callers_future_flags_and_fresh_execution_namespaces():
    import builtins
    with candidate.binding():
        compile_source=candidate.native_module().compile
        source='value: MissingType = 1'
        plain=compile_source(source,'same_source','exec')
        scope=dict(compile=compile_source)
        exec(builtins.compile("from __future__ import annotations\ndef caller():\n return compile('value: MissingType = 1','same_source','exec')",'future_caller','exec'),scope)
        future=scope['caller']()
        assert future is scope['caller']() and future is not plain
        a={};b={};exec(future,a);exec(future,b)
        assert a['__annotations__']==b['__annotations__']==dict(value='MissingType')
        assert a['__annotations__'] is not b['__annotations__']
        with pytest.raises(NameError):exec(plain,{})
