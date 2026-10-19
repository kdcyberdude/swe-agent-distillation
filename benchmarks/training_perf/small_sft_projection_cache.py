"""Elide frozen Q/K/V/O projection replay; keep every native dense input VJP."""
from contextlib import contextmanager
import json
import os
from pathlib import Path

from torch.utils._python_dispatch import _disable_current_modes

import small_sft_late_roots_cache as current
from small_sft_late_support import support_bounds


class Cache:
    def __init__(self, torch, layers, example):
        self.torch, self.layers = torch, layers
        self.tokens, self.start, self.stop = support_bounds(example)
        self.values = {}
        self.stats = dict(bytes=0, peak_bytes=0, saved=0, reused=0,
                          planned_peak_bytes=0, selected_modules=0, backwards=0, expected_backwards=0)

    def save(self, module, value):
        assert module not in self.values
        assert value.ndim == 3 and value.shape[:2] == (1, self.tokens)
        late = self.layers[module] >= 15
        with _disable_current_modes():
            owned = value[:, self.start:self.stop].detach().clone() if late else value.detach()
        size = owned.numel()*owned.element_size()
        assert owned.untyped_storage().nbytes() == size
        self.values[module] = (owned, tuple(value.shape), owned._version, size, late)
        self.stats['bytes'] += size
        self.stats['peak_bytes'] = max(self.stats['peak_bytes'], self.stats['bytes'])
        self.stats['saved'] += 1
        assert self.stats['bytes'] <= self.stats['planned_peak_bytes']

    def take(self, module):
        value, shape, version, size, late = self.values.pop(module)
        assert value._version == version, 'Projection replay payload mutated'
        if late:
            with _disable_current_modes():
                result = self.torch.zeros(shape, device=value.device, dtype=value.dtype)
                result[:, self.start:self.stop].copy_(value)
        else:
            result = value
        self.stats['bytes'] -= size
        self.stats['reused'] += 1
        return result


def forward(torch, module, original, state, cache):
    class Frozen(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs):
            assert not module.weight.requires_grad and module.bias is None
            assert inputs.dtype == module.weight.dtype and inputs.ndim == 3
            ctx.save_for_backward(module.weight)
            ctx.input_shape = tuple(inputs.shape)
            if state['replay']:
                return cache.take(module)
            cache.stats['expected_backwards'] += int(ctx.needs_input_grad[0])
            result = original(inputs)
            cache.save(module, result)
            return result

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, incoming):
            weight, = ctx.saved_tensors
            # Same full-size product as native frozen LinearBackward. No dW.
            gradient = incoming.reshape(-1, weight.shape[0]).mm(weight).view(ctx.input_shape)
            cache.stats['backwards'] += 1
            return gradient

    return Frozen.apply


def base(module):
    return getattr(module, 'base_layer', module)


@contextmanager
def install(torch, gemma, state, example):
    cls = gemma.Gemma4TextModel
    original = cls.gradient_checkpointing_enable
    owned = 'gradient_checkpointing_enable' in cls.__dict__
    replacements = []
    layers = {}
    cache = Cache(torch, layers, example)

    def enable(text, *args, **kwargs):
        assert not replacements and len(text.layers) == 35
        result = original(text, *args, **kwargs)
        for index, layer in enumerate(text.layers):
            attention = layer.self_attn
            assert attention.is_kv_shared_layer == (index >= 15)
            names = ('q_proj', 'o_proj') if index >= 15 else ('q_proj', 'k_proj', 'v_proj', 'o_proj')
            for name in names:
                module = base(getattr(attention, name))
                assert isinstance(module, torch.nn.Linear) and module.bias is None
                assert module.weight.dtype == torch.bfloat16 and not module.weight.requires_grad
                assert module not in layers
                layers[module] = index
                rows = cache.stop-cache.start if index >= 15 else cache.tokens
                cache.stats['planned_peak_bytes'] += rows*module.out_features*2
                old = module.forward
                new = forward(torch, module, old, state, cache)
                replacements.append((module, old, new, 'forward' in module.__dict__))
                module.forward = new
        assert len(replacements) == 100
        cache.stats['selected_modules'] = len(replacements)
        return result

    cls.gradient_checkpointing_enable = enable
    try:
        yield cache
        assert not cache.values and cache.stats['bytes'] == 0
        assert cache.stats['saved'] == cache.stats['reused']
        assert cache.stats['backwards'] == cache.stats['expected_backwards']
        assert cache.stats['peak_bytes'] == cache.stats['planned_peak_bytes']
    finally:
        assert cls.gradient_checkpointing_enable is enable
        for module, old, new, had_own_forward in reversed(replacements):
            assert module.forward is new
            if had_own_forward:
                module.forward = old
            else:
                del module.forward
        if owned:
            cls.gradient_checkpointing_enable = original
        else:
            del cls.gradient_checkpointing_enable
        cache.stats['restored'] = True


@contextmanager
def binding(torch, gemma, **kwargs):
    rank = int(os.environ.get('LOCAL_RANK', '0'))
    fixture = Path(__file__).parent/'research/e2b-sft-32k-context-resume-20261011-long-e2b-v1.json'
    example = json.loads(fixture.read_text())['examples'][rank]
    with current.binding(torch, gemma, **kwargs) as state:
        with install(torch, gemma, state, example) as cache:
            state['projection_cache'] = cache.stats
            yield state
