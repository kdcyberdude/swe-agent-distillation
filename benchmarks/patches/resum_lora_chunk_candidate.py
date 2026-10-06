"""Opt-in bounded-memory LoRA delta for the Gemma training probe.

Install on a policy instance after ``make_policy`` and before FSDP wrapping.
The base projection and FP32 LoRA parameters retain their original semantics.
"""

from types import MethodType

import torch


class _ChunkedDelta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, b, scaling, chunk_size):
        ctx.save_for_backward(x, a, b)
        ctx.scaling = scaling
        ctx.chunk_size = chunk_size
        result = x.new_empty((*x.shape[:-1], b.shape[0]))
        # Sequence slices bound both x.float() and the full-width FP32 delta.
        for start in range(0, x.shape[-2], chunk_size):
            size = min(chunk_size, x.shape[-2] - start)
            rows = x.narrow(-2, start, size).float()
            delta = torch.nn.functional.linear(torch.nn.functional.linear(rows, a), b)
            result.narrow(-2, start, size).copy_((delta * scaling).to(x.dtype))
        return result

    @staticmethod
    def backward(ctx, grad_output):
        x, a, b = ctx.saved_tensors
        need_x, need_a, need_b = ctx.needs_input_grad[:3]
        dx = torch.empty_like(x) if need_x else None
        da = torch.zeros_like(a) if need_a else None
        db = torch.zeros_like(b) if need_b else None
        for start in range(0, x.shape[-2], ctx.chunk_size):
            size = min(ctx.chunk_size, x.shape[-2] - start)
            x_rows = x.narrow(-2, start, size).float().reshape(-1, a.shape[1])
            g_rows = (grad_output.narrow(-2, start, size).float() * ctx.scaling)
            g_rows = g_rows.reshape(-1, b.shape[0])
            if need_b:
                hidden = x_rows @ a.T
                db.addmm_(g_rows.T, hidden)
            if need_x or need_a:
                hidden_grad = g_rows @ b
                if need_a:
                    da.addmm_(hidden_grad.T, x_rows)
                if need_x:
                    dx.narrow(-2, start, size).copy_(
                        (hidden_grad @ a).reshape(x.narrow(-2, start, size).shape).to(x.dtype)
                    )
        return dx, da, db, None, None


def chunked_delta(x, a, b, scaling, chunk_size=1024):
    if x.ndim < 2 or chunk_size <= 0:
        raise ValueError("Expected a sequence dimension and positive chunk size")
    return _ChunkedDelta.apply(x, a, b, scaling, chunk_size)


def install_chunked_lora(policy, *, chunk_size=1024):
    """Replace only q/v LoRA forwards on this policy instance."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    def forward(self, x):
        delta = chunked_delta(x, self.lora_A.weight, self.lora_B.weight,
                              self.scaling, chunk_size)
        return self.base_layer(x) + delta

    text_model = getattr(policy, "text_model", policy)
    installed = 0
    expected = 0
    for layer in text_model.layers:
        for name in ("q_proj", "v_proj"):
            module = getattr(layer.self_attn, name)
            parts = tuple(hasattr(module, key) for key in ("base_layer", "lora_A", "lora_B"))
            if not any(parts) and not isinstance(module, torch.nn.Linear):
                continue
            expected += 1
            if not all(parts):
                raise TypeError(f"Incomplete trainer LoRA projection: {name}")
            module.forward = MethodType(forward, module)
            installed += 1
    layer_types = getattr(getattr(text_model, "config", None), "layer_types", None)
    checkpoint_expected = (sum(2 if kind == "sliding_attention" else 1
                               for kind in layer_types) if layer_types else expected)
    if installed != expected or installed != checkpoint_expected:
        raise TypeError("Not every expected trainer LoRA projection was patched")
    policy._chunked_lora_delta_count = installed
    return policy
