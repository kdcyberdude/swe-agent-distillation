"""One-layer exact BF16 frozen-weight cache under original raw VJP leases."""
from contextlib import contextmanager
from types import MethodType

FAILED_CACHES=[]
MAX_BYTES=1200*2**20


def identity(value):
    return (value.data_ptr(),value._version,tuple(value.shape),tuple(value.stride()),
            value.storage_offset(),value.dtype,str(value.device))


@contextmanager
def binding(weights,*,enabled=False):
    assert enabled is True
    backend=weights.backend;owner=backend.owner
    original=owner.decode_weight;enter=weights.enter_layer;clear=backend.clear_prepared
    state=dict(window=None,values={},bytes=0)
    stats=dict(hits=0,misses=0,maximum_bytes=0,restored=False,arithmetic_changed=False)
    def evict():
        state['values'].clear();state['bytes']=0;state['window']=None
    def decode(q,scales):
        stack=backend.local.layers
        assert stack and weights.cursor.stage=='inner_backward' and weights.cursor.window[0]=='backward'
        context=(owner.generation,weights.epoch,tuple(weights.cursor.window),stack[-1])
        if state['window']!=context:evict();state['window']=context
        key=(identity(q),identity(scales))
        if key in state['values']:
            result,stamp=state['values'][key]
            assert identity(result)==stamp
            stats['hits']+=1
            return result
        result=original(q,scales)
        size=result.numel()*result.element_size()
        assert state['bytes']+size<=MAX_BYTES
        state['values'][key]=(result,identity(result));state['bytes']+=size
        stats['misses']+=1;stats['maximum_bytes']=max(stats['maximum_bytes'],state['bytes'])
        return result
    def layer(_weights,index):
        if state['window'] is not None and state['window'][-1]!=index:evict()
        return enter(index)
    def prepared(_backend):
        evict()
        return clear()
    layer_method=MethodType(layer,weights);clear_method=MethodType(prepared,backend)
    owner.decode_weight=decode;weights.enter_layer=layer_method;backend.clear_prepared=clear_method
    try:yield stats
    finally:
        if weights.failed:
            FAILED_CACHES.append(state)
        else:
            assert owner.decode_weight is decode and weights.enter_layer is layer_method and backend.clear_prepared is clear_method
            evict();owner.decode_weight=original;weights.enter_layer=enter;backend.clear_prepared=clear
            stats['restored']=True
