"""Default-off frozen native norm chunks with one resident output and input VJP.

The native forward and original chunk VJP are unchanged. Frozen norm weights
are required; this cannot replace a norm with trainable scale parameters.
"""
from contextlib import contextmanager
from types import MethodType, SimpleNamespace


def create(torch, original, *, enabled=False):
    if not enabled or original.__name__ != 'qat_actor_eager_native_norm_forward_v2':
        raise ValueError('Explicit original frozen native norm binding')

    class RetiredChunks(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs, weight, stem, eps):
            if (inputs.dtype != torch.bfloat16 or not inputs.is_cuda
                    or inputs.ndim not in (3, 4) or inputs.shape[0] != 1
                    or not 0 < inputs.shape[1] <= 32768 or float(eps) != 1e-6
                    or (weight is not None and (weight.requires_grad
                        or weight.dtype != torch.bfloat16
                        or tuple(weight.shape) != (inputs.shape[-1],)))):
                raise ValueError('Exact frozen BF16 native norm geometry')
            ctx.has_weight, ctx.eps = weight is not None, eps
            if ctx.needs_input_grad[0]:
                ctx.save_for_backward(inputs, weight) if ctx.has_weight else ctx.save_for_backward(inputs)
            output = torch.empty(inputs.shape, device=inputs.device, dtype=inputs.dtype)
            for start in range(0, inputs.shape[1], original.TOKEN_CHUNK):
                part = inputs[:, start:start + original.TOKEN_CHUNK]
                value = original.eager_norm_fixed(part, weight, stem, eps)
                output[:, start:start + original.TOKEN_CHUNK].copy_(value)
                del value
            original.clear_native_marlin_gpu_cache()
            return output

        @staticmethod
        def backward(ctx, incoming):
            if torch.is_grad_enabled() or ctx.needs_input_grad[1]:
                raise ValueError('First-order input VJP with frozen scale only')
            if not ctx.needs_input_grad[0]:
                return None, None, None, None
            saved = ctx.saved_tensors
            inputs, weight = saved[0], saved[1] if ctx.has_weight else None
            output = torch.empty(inputs.shape, device=inputs.device, dtype=inputs.dtype)
            for start in range(0, inputs.shape[1], original.TOKEN_CHUNK):
                part = inputs[:, start:start + original.TOKEN_CHUNK]
                local = SimpleNamespace(has_weight=ctx.has_weight, eps=ctx.eps,
                    needs_input_grad=(True, False, False, False),
                    saved_tensors=(part, weight) if ctx.has_weight else (part,))
                dx, dw, _, _ = original.EagerNormReleasedCacheVJP.backward(
                    local, incoming[:, start:start + original.TOKEN_CHUNK])
                if dw is not None:
                    raise ValueError('Frozen original norm weight gradient')
                output[:, start:start + original.TOKEN_CHUNK].copy_(dx)
                del dx
            return output, None, None, None

    def forward(module, inputs):
        weight = module.weight if module.with_scale else None
        return RetiredChunks.apply(inputs, weight, module._actor_eager_norm_stem, module.eps)
    return forward


@contextmanager
def binding(policy, torch, original, *, enabled=False):
    forward = create(torch, original, enabled=enabled)
    modules = [m for m in policy.modules() if hasattr(m, '_actor_eager_norm_stem')]
    if (len(modules) != 421 or sum(m.with_scale for m in modules) != 361
            or any(m.forward.__func__ is not original.chunked_forward
                or (m.with_scale and m.weight.requires_grad) for m in modules)):
        raise ValueError('All421 original frozen native norm methods')
    restores = []
    for module in modules:
        replacement = MethodType(forward, module)
        restores.append((module, module.forward, replacement))
        module.forward = replacement
    try:
        yield
    finally:
        for module, old, replacement in reversed(restores):
            if module.forward is not replacement:
                raise ValueError('Owned norm method changed')
            module.forward = old


if __name__ == '__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
