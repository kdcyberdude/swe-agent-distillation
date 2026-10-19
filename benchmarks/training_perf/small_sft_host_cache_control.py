"""Diagnostic-only exact replay-cache staging; no weight export or speed claim."""
from contextlib import contextmanager
import weakref

from torch.utils._python_dispatch import _disable_current_modes, TorchDispatchMode

from small_sft_flash_repeat import deterministic
import small_sft_late_outputs_cache as outputs
import small_sft_projection_cache as projections


class Saved:
    def __init__(self, value, stats):
        assert value.is_contiguous() and value._version == 0
        self.source, self.version = weakref.ref(value), value._version
        self.device, self.shape, self.dtype = value.device, tuple(value.shape), value.dtype
        self.value = value.detach().to(device='cpu', copy=True)
        self.payload_version = self.value._version
        self.size = self.value.numel()*self.value.element_size()
        assert self.value.untyped_storage().nbytes() == self.size
        self.stats = stats
        stats['bytes'] += self.size
        stats['peak_bytes'] = max(stats['peak_bytes'], stats['bytes'])
        stats['saved'] += 1

    def restore(self):
        assert self.value is not None, 'Host cache already consumed'
        source = self.source()
        assert source is None or source._version == self.version, 'Cache source mutated'
        assert self.value._version == self.payload_version, 'Host cache payload mutated'
        result = self.value.to(device=self.device, copy=True)
        assert result._version == self.version and result.shape == self.shape and result.dtype == self.dtype
        self.value = None
        self.stats['bytes'] -= self.size
        self.stats['reused'] += 1
        return result


def transform(torch, value, stats, *, restore):
    if restore and isinstance(value, Saved):
        return value.restore()
    if not restore and isinstance(value, torch.Tensor):
        return Saved(value, stats)
    if isinstance(value, tuple):
        return tuple(transform(torch, part, stats, restore=restore) for part in value)
    return value


class HostOutputs(dict):
    def __init__(self, torch, stats):
        self.torch, self.stats = torch, stats

    def __setitem__(self, key, value):
        assert key not in self
        with _disable_current_modes():
            super().__setitem__(key, transform(self.torch, value, self.stats, restore=False))

    def pop(self, key):
        with _disable_current_modes():
            return transform(self.torch, super().pop(key), self.stats, restore=True)


class LocalDeterministic(TorchDispatchMode):
    def __init__(self, torch, stats):
        self.torch, self.stats = torch, stats
        self.operation = torch.ops.aten._flash_attention_backward.default

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        if op is self.operation:
            with deterministic(self.torch, True):
                result = op(*args, **(kwargs or {}))
            self.stats['deterministic_local_backwards'] += 1
            return result
        return op(*args, **(kwargs or {}))


@contextmanager
def binding(torch, state):
    assert not state['outputs'] and state['bytes'] == 0 and not state['replay']
    old_outputs = state['outputs']
    stats = dict(bytes=0, peak_bytes=0, saved=0, reused=0, deterministic_local_backwards=0, restored=False)
    staged = HostOutputs(torch, stats)
    old_set, old_pop = outputs.Outputs.__setitem__, outputs.Outputs.pop
    old_save, old_take = projections.Cache.save, projections.Cache.take

    def set_output(self, key, value):
        old_set(self, key, value)
        with _disable_current_modes():
            dict.__setitem__(self, key, transform(torch, dict.__getitem__(self, key), stats, restore=False))

    def pop_output(self, key):
        with _disable_current_modes():
            dict.__setitem__(self, key, transform(torch, dict.__getitem__(self, key), stats, restore=True))
        return old_pop(self, key)

    def save_projection(self, key, value):
        old_save(self, key, value)
        with _disable_current_modes():
            self.values[key] = transform(torch, self.values[key], stats, restore=False)

    def take_projection(self, key):
        with _disable_current_modes():
            self.values[key] = transform(torch, self.values[key], stats, restore=True)
        return old_take(self, key)

    state['outputs'] = staged
    outputs.Outputs.__setitem__, outputs.Outputs.pop = set_output, pop_output
    projections.Cache.save, projections.Cache.take = save_projection, take_projection
    try:
        with LocalDeterministic(torch, stats):
            yield stats
        assert not staged and stats['bytes'] == 0 and stats['saved'] == stats['reused']
    finally:
        assert state['outputs'] is staged
        assert outputs.Outputs.__setitem__ is set_output and outputs.Outputs.pop is pop_output
        assert projections.Cache.save is save_projection and projections.Cache.take is take_projection
        state['outputs'] = old_outputs
        outputs.Outputs.__setitem__, outputs.Outputs.pop = old_set, old_pop
        projections.Cache.save, projections.Cache.take = old_save, old_take
        stats['restored'] = True
