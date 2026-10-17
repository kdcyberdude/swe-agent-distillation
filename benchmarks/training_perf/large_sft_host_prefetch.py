"""One-layer host prefetch prototype with unchanged decoder arithmetic.

Enqueue each local lookahead root before its record, one layer ahead of use.
Consume each copy exactly once through the original decoder backward traversal.
This source is CPU-screened only until its explicit GPU proofs are admitted.
"""
from contextlib import contextmanager
import inspect
import textwrap
from types import MethodType

try:
    from . import large_sft_single_bf16_high_pipeline as parent
    from . import large_sft_token_values as values
    from . import large_sft_local_KV_lookahead as lookahead
except ImportError:
    import large_sft_single_bf16_high_pipeline as parent
    import large_sft_token_values as values
    import large_sft_local_KV_lookahead as lookahead


ROOT_CONSUME='''    current=self.torch.cuda.current_stream(self.values.device);current.wait_event(ready)
    root.record_stream(current);self.extra_events.append(ready);self.extra_root_bytes+=root.numel()*2
    return root
'''


def root_enqueue_source():
    original=textwrap.dedent(inspect.getsource(lookahead.Layer.previous_root))
    assert original.count(ROOT_CONSUME)==1
    changed=original.replace(ROOT_CONSUME,'    return root,ready\n',1)
    assert changed.replace('    return root,ready\n',ROOT_CONSUME,1)==original
    return changed


_scope=dict(vars(lookahead))
exec(compile(root_enqueue_source(),__file__+':root_enqueue_only','exec'),_scope)
enqueue_root=_scope['previous_root']


@contextmanager
def preload(layers,start):
    assert layers and start>=0 and start%1024==0
    assert all('values' in vars(layer) and 'index' in vars(layer) for layer in layers),'Concrete layer states required; document proxies are not admitted'
    order=list(reversed(layers));owned={layer.values for layer in layers}
    assert len(owned)==len(layers)
    original_prefetch=values.Cache.prefetch;original_root=lookahead.Layer.previous_root
    assert all(layer.values.prefetch.__func__ is original_prefetch for layer in layers)
    assert all(layer.previous_root.__func__ is original_root for layer in layers if layer.index%6!=5)
    records={};roots={};primed=set();called=[];restores=[]
    counts=dict(record_enqueues=0,record_claims=0,root_enqueues=0,root_claims=0)
    def prime(layer):
        assert layer not in primed
        if layer.index%6!=5 and start:
            roots[layer]=(start-1024,*enqueue_root(layer,start-1024))
            counts['root_enqueues']+=1
        original_prefetch(layer.values,start)
        records[layer.values]=start;primed.add(layer);counts['record_enqueues']+=1
    def prefetch(cache,position):
        if cache not in owned:return original_prefetch(cache,position)
        assert cache in records and records.pop(cache)==position==start,'Missing/wrong/duplicate prefetch claim'
        assert cache.pending is not None and cache.pending[0]==start
        counts['record_claims']+=1
    def root(layer,position):
        if layer not in layers:return original_root(layer,position)
        assert layer in roots,'Missing/duplicate root prefetch claim'
        expected,result,ready=roots.pop(layer);assert position==expected
        assert layer.host_version==layer.values.host._version
        current=layer.torch.cuda.current_stream(layer.values.device);current.wait_event(ready)
        result.record_stream(current);layer.extra_events.append(ready);layer.extra_root_bytes+=result.numel()*2
        counts['root_claims']+=1;return result
    missing=object()
    values.Cache.prefetch=prefetch;lookahead.Layer.previous_root=root
    try:
        for index,layer in enumerate(order):
            original=layer.backward;previous=layer.__dict__.get('backward',missing)
            def backward(self,position,incoming,parameters,_index=index,_original=original):
                assert self is order[_index] and position==start and len(called)==_index
                called.append(self)
                if _index==0:prime(self)
                else:assert self in primed
                if _index+1<len(order):prime(order[_index+1])
                return _original(position,incoming,parameters)
            replacement=MethodType(backward,layer);layer.backward=replacement
            restores.append((layer,previous,replacement))
        yield counts
        assert called==order and not records and not roots
        assert counts['record_enqueues']==counts['record_claims']==len(layers)
        assert counts['root_enqueues']==counts['root_claims']==sum(layer.index%6!=5 for layer in layers)*(start>0)
        assert all(layer.values.pending is None for layer in layers)
    finally:
        assert values.Cache.prefetch is prefetch and lookahead.Layer.previous_root is root
        values.Cache.prefetch=original_prefetch;lookahead.Layer.previous_root=original_root
        for layer,previous,replacement in reversed(restores):
            assert layer.backward is replacement
            if previous is missing:del layer.backward
            else:layer.backward=previous


class Stage(parent.Stage):
    def backward(self,start,incoming,parameters):
        with preload(self.layers,start) as counts:
            result=super().backward(start,incoming,parameters)
        self.host_prefetch_scopes=getattr(self,'host_prefetch_scopes',[])
        self.host_prefetch_scopes.append(dict(start=start,**counts));return result

    def finish(self):
        report=super().finish();scopes=self.host_prefetch_scopes
        assert [row['start'] for row in scopes]==list(reversed(range(0,self.layers[0].total,1024)))
        self.host_prefetch_scopes=[]
        return {**report,'host_prefetch':dict(scopes=scopes,one_layer_ahead=True,root_before_record=True)}
