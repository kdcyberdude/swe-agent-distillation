from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_host_prefetch as m


def setup(monkeypatch):
    log=[]
    class Tensor:
        def record_stream(self,stream):log.append('record_stream')
        def numel(self):return 1024*5376
    def original_prefetch(cache,start):
        assert cache.pending is None;cache.pending=(start,);log.append(('record_copy',cache.index,start))
    def enqueue(layer,start):
        assert layer.host_version==layer.values.host._version
        log.append(('root_copy',layer.index,start));return Tensor(),object()
    monkeypatch.setattr(m.values.Cache,'prefetch',original_prefetch)
    monkeypatch.setattr(m,'enqueue_root',enqueue)
    stream=SimpleNamespace(wait_event=lambda event:log.append('wait'))
    class Layer(m.lookahead.Layer):
        def __init__(self,index):
            self.index=index;self.values=m.values.Cache.__new__(m.values.Cache)
            self.values.index=index;self.values.pending=None;self.values.device='cuda0'
            self.values.host=SimpleNamespace(_version=9);self.host_version=9
            self.extra_events=[];self.extra_root_bytes=0
            self.torch=SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda device:stream))
        def backward(self,start,incoming,parameters):
            if self.index%6!=5 and start:self.previous_root(start-1024)
            self.values.prefetch(start);assert self.values.pending==(start,)
            self.values.pending=None;log.append(('compute',self.index));return incoming
    return [Layer(i) for i in (3,4,5)],log


def test_next_root_and_record_enqueued_before_current_math_and_consumed_once(monkeypatch):
    layers,log=setup(monkeypatch);result=object()
    with m.preload(layers,31744) as counts:
        for layer in reversed(layers):assert layer.backward(31744,result,[]) is result
    assert counts==dict(record_enqueues=3,record_claims=3,root_enqueues=2,root_claims=2)
    assert log.index(('root_copy',4,30720))<log.index(('record_copy',4,31744))<log.index(('compute',5))
    assert log.index(('root_copy',3,30720))<log.index(('record_copy',3,31744))<log.index(('compute',4))
    assert [x for x in log if isinstance(x,tuple) and x[0]=='compute']==[('compute',5),('compute',4),('compute',3)]
    assert all('backward' not in layer.__dict__ for layer in layers)


def test_final_block_has_no_invalid_negative_lookahead(monkeypatch):
    layers,log=setup(monkeypatch)
    with m.preload(layers,0) as counts:
        for layer in reversed(layers):layer.backward(0,None,[])
    assert counts['root_enqueues']==counts['root_claims']==0
    assert not any(isinstance(x,tuple) and x[0]=='root_copy' for x in log)


def test_failure_restores_owned_methods_and_rejects_out_of_order_traversal(monkeypatch):
    layers,_=setup(monkeypatch);original=m.values.Cache.prefetch;root=m.lookahead.Layer.previous_root
    with pytest.raises(AssertionError):
        with m.preload(layers,1024):layers[0].backward(1024,None,[])
    assert m.values.Cache.prefetch is original and m.lookahead.Layer.previous_root is root
    assert all('backward' not in layer.__dict__ for layer in layers)


def test_duplicate_record_claim_and_changed_host_rejected(monkeypatch):
    layers,_=setup(monkeypatch)
    with pytest.raises(AssertionError,match='prefetch claim'):
        with m.preload(layers,1024):
            layers[-1].backward(1024,None,[])
            layers[-1].values.prefetch(1024)
    layers,_=setup(monkeypatch)
    with pytest.raises(AssertionError):
        with m.preload(layers,1024):
            layers[-1].backward(1024,None,[])
            layers[1].values.host._version+=1
            layers[1].backward(1024,None,[])


def test_root_enqueue_preserves_original_copy_and_mutation_guard_source():
    changed=m.root_enqueue_source()
    assert 'self.host_version==self.values.host._version' in changed
    assert 'non_blocking=True' in changed and 'ready.record(self.values.stream)' in changed
    assert 'current.wait_event' not in changed and changed.endswith('    return root,ready\n')


def test_document_proxies_rejected_before_any_global_method_is_patched(monkeypatch):
    from benchmarks.training_perf.large_sft_document_stage import Layer
    layers,_=setup(monkeypatch);original=m.values.Cache.prefetch
    proxies=[Layer((layer,layer),[0]) for layer in layers]
    with pytest.raises(AssertionError,match='document proxies are not admitted'):
        with m.preload(proxies,1024):pass
    assert m.values.Cache.prefetch is original
