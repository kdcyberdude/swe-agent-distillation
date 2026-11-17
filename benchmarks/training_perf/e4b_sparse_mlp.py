"""Exact-zero-row rematerialization for a deterministic pointwise LoRA MLP.

The caller supplies the original forward and its six trainable adapter tensors.
The original retains responsibility for every dtype/cast/activation boundary.
Inputs, parameters and module state must remain unchanged until backward, and
operands must be finite. This primitive supports first-order gradients only.
"""
import torch
from torch.autograd.function import once_differentiable


class _SparseMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, original, x, stats, *parameters):
        ctx.original = original
        ctx.stats = stats
        ctx.save_for_backward(x, *parameters)
        return original(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, incoming):
        x, *parameters = ctx.saved_tensors
        incoming_rows = incoming.reshape(-1, incoming.shape[-1])
        indices = incoming_rows.ne(0).any(dim=-1).nonzero().flatten()
        total, active = incoming_rows.shape[0], indices.numel()
        if ctx.stats is not None:
            for key, value in [('backward_calls', 1), ('total_rows', total),
                               ('active_rows', active), ('skipped_rows', total - active),
                               ('all_zero_calls', int(active == 0))]:
                ctx.stats[key] = ctx.stats.get(key, 0) + value
        if active == 0:
            dx = torch.zeros_like(x) if ctx.needs_input_grad[1] else None
            return (None, dx, None, *(torch.zeros_like(p) for p in parameters))

        # Keep the original number of dimensions, compacting all row axes.
        compact_shape = (1,) * (x.ndim - 2) + (active, x.shape[-1])
        with torch.enable_grad():
            compact = x.reshape(-1, x.shape[-1]).index_select(0, indices).detach()
            compact = compact.reshape(compact_shape).requires_grad_(ctx.needs_input_grad[1])
            output = ctx.original(compact)
            inputs = (compact, *parameters) if ctx.needs_input_grad[1] else tuple(parameters)
            gradients = torch.autograd.grad(output, inputs,
                incoming_rows.index_select(0, indices).reshape_as(output))
        dx = None
        if ctx.needs_input_grad[1]:
            dx = torch.zeros((total, x.shape[-1]), device=x.device, dtype=x.dtype)
            dx.index_copy_(0, indices, gradients[0].reshape(active, x.shape[-1]))
            dx = dx.reshape_as(x)
            gradients = gradients[1:]
        return (None, dx, None, *gradients)


def apply_sparse_mlp(original, X, parameters, optional_stats=None):
    """Call the full native forward; recompute/VJP only exact-nonzero dY rows.

    ``original`` must act independently on the final-axis rows and accept their
    compacted shape. ``parameters`` must contain all six original, trainable
    gate/up/down adapter tensors, which the callable uses directly. Frozen base
    weights stay owned by that callable. All-zero backward returns explicit
    adapter zeros so optimizers still perform their native weight decay.

    Optional dictionary counters describe actual backward rows omitted from
    recomputation and rowwise matrix work. They are not a FLOP, timing or MFU
    ledger; compaction, zero-fill and changed reduction geometry still cost work.
    """
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        return original(X)
    parameters = tuple(parameters)
    if len(parameters) != 6 or not all(p.requires_grad for p in parameters):
        raise ValueError('All six trainable MLP adapter tensors are required')
    return _SparseMLP.apply(original, X, optional_stats, *parameters)
