"""Bounded frozen-MLP output reuse with original chunk1024 native input VJPs."""
from contextlib import contextmanager, nullcontext
from functools import partial


def make_forward(torch, original, state):
    class Frozen(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs, module):
            ctx.save_for_backward(inputs)
            ctx.module = module
            if state['replay']:
                result = state['outputs'].pop(module)
                state['bytes'] -= result.numel() * result.element_size()
                state['reused'] += 1
                return result
            parts = []
            for part in inputs.split(1024, dim=1):
                # Preserve useful-work hooks without retaining a transient graph
                # in the enclosing nonreentrant decoder checkpoint.
                with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(lambda x: x.detach(), lambda x: x):
                    result = original(module, part)
                parts.append(result.detach())
            result = torch.cat(parts, dim=1)
            if module in state['outputs']:
                raise RuntimeError('MLP output replay cache was not consumed')
            state['outputs'][module] = result.detach()
            state['bytes'] += result.numel() * result.element_size()
            state['peak_bytes'] = max(state['peak_bytes'], state['bytes'])
            state['saved'] += 1
            if state['bytes'] > state['max_bytes']:
                raise RuntimeError('MLP output cache exceeds declared bound')
            return result

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, incoming):
            (inputs,) = ctx.saved_tensors
            gradients = []
            for part, gradient in zip(inputs.split(1024, dim=1), incoming.split(1024, dim=1)):
                with torch.enable_grad():
                    part = part.detach().requires_grad_(True)
                    result = ctx.module.act_fn(ctx.module.gate_proj(part)) * ctx.module.up_proj(part)
                    middle_gradient = torch.mm(gradient.reshape(-1, gradient.shape[-1]),
                                               ctx.module.down_proj.weight).reshape_as(result)
                    gradients.append(torch.autograd.grad(result, part, middle_gradient)[0])
            return torch.cat(gradients, dim=1), None

    def forward(module, inputs):
        if any(p.requires_grad for p in module.parameters()):
            raise ValueError('Frozen MLP required')
        return Frozen.apply(inputs, module)
    return forward


@contextmanager
def binding(torch, gemma, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit MLP replay admission required')
    cls = gemma.Gemma4TextModel
    original_enable = cls.gradient_checkpointing_enable
    owned_enable = 'gradient_checkpointing_enable' in cls.__dict__
    original_mlp = gemma.Gemma4TextMLP.forward
    state = dict(outputs={}, replay=False, bytes=0, peak_bytes=0,
                 max_bytes=4 * 2**30, saved=0, reused=0)
    replacements = []

    @contextmanager
    def phase(replay, context):
        previous = state['replay']
        state['replay'] = replay
        try:
            with context:
                yield
        finally:
            state['replay'] = previous

    def enable(text, *args, **kwargs):
        result = original_enable(text, *args, **kwargs)
        for layer in text.layers:
            original = layer._gradient_checkpointing_func
            old_context = original.keywords.get('context_fn', lambda: (nullcontext(), nullcontext()))

            def contexts(factory=old_context):
                forward, replay = factory()
                return phase(False, forward), phase(True, replay)

            replacement = partial(original.func, *original.args,
                                  **{**original.keywords, 'context_fn': contexts})
            layer._gradient_checkpointing_func = replacement
            replacements.append((layer, original, replacement))
        return result

    replacement = make_forward(torch, original_mlp, state)
    cls.gradient_checkpointing_enable = enable
    gemma.Gemma4TextMLP.forward = replacement
    try:
        yield state
        if state['outputs'] or state['bytes'] or state['saved'] != state['reused']:
            raise RuntimeError('MLP replay cache not fully consumed')
    finally:
        if owned_enable:
            cls.gradient_checkpointing_enable = original_enable
        else:
            del cls.gradient_checkpointing_enable
        gemma.Gemma4TextMLP.forward = original_mlp
        for layer, original, replaced in reversed(replacements):
            if layer._gradient_checkpointing_func is replaced:
                layer._gradient_checkpointing_func = original
