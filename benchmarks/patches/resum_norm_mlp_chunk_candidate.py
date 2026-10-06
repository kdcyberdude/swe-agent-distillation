"""Opt-in bounded recompute for frozen Gemma 4 text q norms and MLPs."""

from types import MethodType

import torch


class _ChunkedFrozenModule(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, original_forward, chunk_size):
        ctx.save_for_backward(x)
        ctx.original_forward = original_forward
        ctx.chunk_size = chunk_size
        result = torch.empty_like(x)
        for start in range(0, x.shape[-2], chunk_size):
            size = min(chunk_size, x.shape[-2] - start)
            part = original_forward(x.narrow(-2, start, size))
            result.narrow(-2, start, size).copy_(part)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None
        dx = torch.empty_like(x)
        for start in range(0, x.shape[-2], ctx.chunk_size):
            size = min(ctx.chunk_size, x.shape[-2] - start)
            with torch.enable_grad():
                part = x.narrow(-2, start, size).detach().requires_grad_(True)
                output = ctx.original_forward(part)
                gradient, = torch.autograd.grad(
                    output, part, grad_output.narrow(-2, start, size))
            dx.narrow(-2, start, size).copy_(gradient)
        return dx, None, None


def install_chunked_norm_mlp(policy, *, chunk_size=1024):
    """Patch frozen q_norm and MLP on each text layer."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    model = getattr(policy, "text_model", policy)
    patched = []
    for index, layer in enumerate(model.layers):
        for name, module in (("self_attn.q_norm", layer.self_attn.q_norm),
                             ("mlp", layer.mlp)):
            if any(parameter.requires_grad for parameter in module.parameters()):
                raise ValueError(f"Chunked {name} requires frozen parameters")
            original_forward = module.forward

            def forward(self, x, *, _original=original_forward):
                return _ChunkedFrozenModule.apply(x, _original, chunk_size)

            module.forward = MethodType(forward, module)
            patched.append(f"layers.{index}.{name}")
    if len(patched) != len(model.layers) * 2:
        raise RuntimeError("Incomplete norm/MLP patch")
    policy._chunked_norm_mlp_modules = patched
    return policy
