"""Native RMS on the exact suffix adjoint support; full original forward remains."""
from contextlib import contextmanager
import weakref

from torch.utils._python_dispatch import _disable_current_modes

from small_sft_late_support import support_bounds


ROLES = ('input_layernorm', 'post_attention_layernorm', 'pre_feedforward_layernorm',
         'post_feedforward_layernorm', 'post_per_layer_input_norm')


def forward(torch, module, original, state, bounds, stats):
    tokens, start, stop = bounds

    class RMS(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs):
            assert inputs.ndim == 3 and inputs.shape[:2] == (1, tokens)
            assert not module.weight.requires_grad
            ctx.source, ctx.version = weakref.ref(inputs), inputs._version
            ctx.shape = tuple(inputs.shape)
            with _disable_current_modes():
                selected = inputs[:, start:stop].detach().clone()
                if state['replay']:
                    output = torch.zeros_like(inputs, memory_format=torch.contiguous_format)
                    output[:, start:stop].copy_(original(selected))
                    stats['replay_forward'] += 1
                else:
                    output = original(inputs)
                    stats['full_forward'] += 1
            ctx.save_for_backward(selected, module.weight)
            return output

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, incoming):
            selected, weight = ctx.saved_tensors
            source = ctx.source()
            assert source is None or source._version == ctx.version, 'RMS input mutated'
            # Reuse the exact installed RMS arithmetic, including its native
            # FP32 derivative chain and BF16 cast, on row-independent inputs.
            with torch.enable_grad(), _disable_current_modes():
                inputs = selected.detach().requires_grad_()
                output = original(inputs)
                gradient, = torch.autograd.grad(output, inputs, incoming[:, start:stop])
            with _disable_current_modes():
                result = torch.zeros_like(incoming, memory_format=torch.contiguous_format)
                result[:, start:stop].copy_(gradient)
            stats['backwards'] += 1
            return result

    return RMS.apply


@contextmanager
def install(torch, gemma, state, example):
    cls = gemma.Gemma4TextModel
    original = cls.gradient_checkpointing_enable
    owned = 'gradient_checkpointing_enable' in cls.__dict__
    replacements = []
    bounds = support_bounds(example)
    stats = dict(selected_modules=0, full_forward=0, replay_forward=0, backwards=0, restored=False)

    def enable(text, *args, **kwargs):
        assert not replacements and len(text.layers) == 35
        result = original(text, *args, **kwargs)
        assert text.config.num_kv_shared_layers == 20
        for layer in text.layers[15:]:
            assert layer.self_attn.is_kv_shared_layer and not layer.enable_moe_block
            for name in ROLES:
                module = getattr(layer, name)
                assert isinstance(module, gemma.Gemma4RMSNorm) and not module.weight.requires_grad
                old = module.forward
                new = forward(torch, module, old, state, bounds, stats)
                replacements.append((module, old, new, 'forward' in module.__dict__))
                module.forward = new
        stats['selected_modules'] = len(replacements)
        assert stats['selected_modules'] == 100
        return result

    cls.gradient_checkpointing_enable = enable
    try:
        yield stats
        assert stats['full_forward'] == stats['replay_forward'] == stats['backwards']
    finally:
        assert cls.gradient_checkpointing_enable is enable
        for module, old, new, had_own in reversed(replacements):
            assert module.forward is new
            if had_own:
                module.forward = old
            else:
                del module.forward
        if owned:
            cls.gradient_checkpointing_enable = original
        else:
            del cls.gradient_checkpointing_enable
        stats['restored'] = True
