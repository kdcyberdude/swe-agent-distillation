"""Elide only gate/up replay for exactly zero incoming rows; retain full VJP GEMMs."""
try:
    from .small_sft_cached_mlp import input_vjp as owned_vjp
except ImportError:
    from small_sft_cached_mlp import input_vjp as owned_vjp


def input_vjp(torch, fast, x, incoming, weights):
    if x.shape != incoming.shape or x.shape[0] != 1 or x.dtype != torch.bfloat16 or incoming.dtype != x.dtype:
        raise ValueError('Fixed single-document BF16 MLP input/gradient required')
    indices = incoming.ne(0).any(dim=-1).reshape(-1).nonzero().flatten()
    if indices.numel() == x.shape[1]:
        return fast.input_vjp(torch, x, incoming, *weights)
    shape = (1, x.shape[1], weights[0].shape[0])
    gate = torch.zeros(shape, device=x.device, dtype=x.dtype)
    up = torch.zeros_like(gate)
    if indices.numel():
        selected = x.index_select(1, indices)
        gate.index_copy_(1, indices, fast.product(torch, selected, weights[0]))
        up.index_copy_(1, indices, fast.product(torch, selected, weights[1]))
    # The three original full-size BF16/F32 gradient GEMMs remain unchanged.
    return owned_vjp(torch, fast, (gate, up), incoming, weights)
