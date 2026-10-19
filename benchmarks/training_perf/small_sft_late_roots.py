"""Pack shared-KV checkpoint roots by exact supervised-row support.

The selected recipe recomputes local FlashAttention and masks global P to zero
where incoming G is exactly zero. No original global LSE is used for an active
query with a changed root. This is not valid for arbitrary checkpointed models.
"""
from contextlib import contextmanager
from functools import wraps
import weakref

from small_sft_late_support import support_bounds


class Saved:
    def __init__(self, value, *, bounds=None, stats=None):
        self.source = weakref.ref(value)
        self.version = value._version
        self.bounds, self.stats = bounds, stats
        self.shape = tuple(value.shape)
        if bounds is None:
            self.value = value.detach()
        else:
            start, stop = bounds
            self.value = value[:, start:stop].detach().clone()
            self.size = self.value.numel()*self.value.element_size()
            assert self.value.untyped_storage().nbytes() == self.size
            stats['bytes'] += self.size
            stats['peak_bytes'] = max(stats['peak_bytes'], stats['bytes'])
            stats['saved'] += 1
        self.payload_version = self.value._version

    def restore(self, torch):
        assert self.value is not None, 'Checkpoint root already consumed'
        source = self.source()
        assert source is None or source._version == self.version, 'Checkpoint input mutated'
        assert self.value._version == self.payload_version, 'Saved checkpoint payload mutated'
        if self.bounds is None:
            return self.value
        start, stop = self.bounds
        result = torch.zeros(self.shape, device=self.value.device, dtype=self.value.dtype)
        result[:, start:stop].copy_(self.value)
        self.value = None
        self.stats['bytes'] -= self.size
        self.stats['reused'] += 1
        return result


def wrap(torch, original, example, stats):
    tokens, start, stop = support_bounds(example)

    @wraps(original)
    def call(function, *args, **kwargs):
        assert args and args[0].ndim == 3 and args[0].shape[:2] == (1, tokens)
        root = weakref.ref(args[0])
        packed = 0

        def pack(value):
            nonlocal packed
            if value is root():
                packed += 1
                assert packed == 1
                return Saved(value, bounds=(start, stop), stats=stats)
            return Saved(value)

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda saved: saved.restore(torch)):
            result = original(function, *args, **kwargs)
        assert packed == 1, 'Expected this Torch checkpoint version to save one root through hooks'
        return result

    return call


@contextmanager
def binding(torch, gemma, *, example):
    cls = gemma.Gemma4TextModel
    original = cls.gradient_checkpointing_enable
    owned = 'gradient_checkpointing_enable' in cls.__dict__
    replacements = []
    stats = dict(bytes=0, peak_bytes=0, saved=0, reused=0, layers=[], restored=False)

    def enable(text, *args, **kwargs):
        assert not replacements
        result = original(text, *args, **kwargs)
        assert len(text.layers) == 35 and text.config.num_kv_shared_layers == 20
        for index, layer in enumerate(text.layers[15:], 15):
            assert layer.self_attn.is_kv_shared_layer and layer.gradient_checkpointing
            old = layer._gradient_checkpointing_func
            new = wrap(torch, old, example, stats)
            layer._gradient_checkpointing_func = new
            replacements.append((layer, old, new))
            stats['layers'].append(index)
        return result

    cls.gradient_checkpointing_enable = enable
    try:
        yield stats
        assert stats['bytes'] == 0 and stats['saved'] == stats['reused']
        assert stats['layers'] == list(range(15, 35))
    finally:
        assert cls.gradient_checkpointing_enable is enable
        for layer, old, new in reversed(replacements):
            assert layer._gradient_checkpointing_func is new
            layer._gradient_checkpointing_func = old
        if owned:
            cls.gradient_checkpointing_enable = original
        else:
            del cls.gradient_checkpointing_enable
        stats['restored'] = True
