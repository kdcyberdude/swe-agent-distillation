"""Bounded pinned staging of original prepared weights during decode."""
from collections import deque


class Pinned:
    def __init__(self,value):
        self.value=value.pin_memory()
    def to(self,device):
        return self.value.to(device,non_blocking=True)


def install(torch,native,actor,audit):
    original=native._native_prepared
    forward=actor.text_model.forward
    enabled=False
    layer=None
    pending=deque()
    audit.update(qat_pinned_staging_layers_limit=3,qat_pinned_staging_bytes=0,
                 qat_pinned_staging_layer_waits=0)

    def finish_layer():
        event=torch.cuda.Event()
        event.record()
        pending.append(event)
        if len(pending)>2:
            pending.popleft().synchronize()
            audit['qat_pinned_staging_layer_waits']+=1

    def prepared(spec,device):
        nonlocal layer
        if not enabled:return original(spec,device)
        if layer!=spec['layer']:
            if layer is not None:finish_layer()
            layer=spec['layer']
        key=(spec['path'],spec['group_stems'],spec['group_shape'])
        cache=native._GPU_CACHE.get(device.index)
        if cache and cache['layer']==spec['layer'] and key in cache['items']:
            return original(spec,device)
        values=native._CPU_CACHE[key]
        staged=tuple(Pinned(v) for v in values)
        audit['qat_pinned_staging_bytes']+=sum(v.numel()*v.element_size() for v in values)
        native._CPU_CACHE[key]=staged
        try:
            return original(spec,device)
        finally:
            native._CPU_CACHE[key]=values

    def decode(*args,**kwargs):
        nonlocal enabled,layer
        ids=kwargs.get('input_ids',args[0] if args else None)
        enabled=ids is not None and ids.shape[-1]==1
        if enabled and torch.is_grad_enabled():raise ValueError('Async weights are decode only')
        layer=None
        try:
            return forward(*args,**kwargs)
        finally:
            if enabled and layer is not None:finish_layer()
            while pending:pending.popleft().synchronize()
            enabled=False
            layer=None

    native._native_prepared=prepared
    actor.text_model.forward=decode
    def restore():
        if native._native_prepared is not prepared or actor.text_model.forward is not decode:
            raise ValueError('Async staging binding changed unexpectedly')
        native._native_prepared=original
        actor.text_model.forward=forward
    return restore
