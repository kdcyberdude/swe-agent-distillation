"""Release unused backing storage of native sliding-window inference caches."""


def compact(torch, layer, audit):
    for name in ('keys','values'):
        value = getattr(layer,name)
        storage_bytes = value.untyped_storage().nbytes()
        represented_bytes = value.numel()*value.element_size()
        if storage_bytes > 2*represented_bytes:
            copied = value.clone(memory_format=torch.contiguous_format)
            if not torch.equal(value,copied):
                raise ValueError('Compacting a native cache tail changed represented values')
            setattr(layer,name,copied)
            audit['qat_cache_tails_compacted'] = audit.get('qat_cache_tails_compacted',0)+1
            audit['qat_cache_unused_storage_bytes_released'] = audit.get('qat_cache_unused_storage_bytes_released',0)+(storage_bytes-represented_bytes)


def install(torch, audit):
    from transformers.cache_utils import DynamicSlidingWindowLayer
    original = DynamicSlidingWindowLayer.update
    def update(layer,*args,**kwargs):
        full = original(layer,*args,**kwargs)
        if not torch.is_grad_enabled():
            compact(torch,layer,audit)
        return full
    DynamicSlidingWindowLayer.update = update
    def restore():
        if DynamicSlidingWindowLayer.update is not update:
            raise ValueError('Native cache update changed unexpectedly')
        DynamicSlidingWindowLayer.update = original
    return restore
