"""Opt-in FP32 CUTLASS attention over represented BF16 Q/K/V and gradients.

Use the installed ATen sliding causal mask without a quadratic bias allocation.
Independent head partitions bound FP32 temporaries; GQA gradients accumulate
in FP32 before the original BF16 interface. Numerical qualification is separate.
"""
from types import SimpleNamespace

try:
    from . import large_sft_native_pack_attention as native
except ImportError:
    import large_sft_native_pack_attention as native

LENGTHS = native.LENGTHS


def head_parts(query_heads, kv_heads):
    groups = query_heads // kv_heads
    assert query_heads % kv_heads == 0
    for kv in range(kv_heads):
        for offset in range(0, groups, 2):
            yield kv, kv * groups + offset, kv * groups + min(offset + 2, groups)


def compute(torch, q, k, v, window, incoming=None):
    length, dim = q.shape[2:]
    output = torch.empty((1, length, q.shape[1], dim), device=q.device, dtype=q.dtype)
    if incoming is not None:
        dq = torch.empty_like(q)
        dk, dv = torch.zeros_like(k, dtype=torch.float32), torch.zeros_like(v, dtype=torch.float32)
    for kv, first, last in head_parts(q.shape[1], k.shape[1]):
        query = q[:, first:last].transpose(1, 2).float().contiguous()
        key = k[:, kv:kv+1].expand(-1, last-first, -1, -1).transpose(1, 2).float().contiguous()
        value = v[:, kv:kv+1].expand(-1, last-first, -1, -1).transpose(1, 2).float().contiguous()
        part, lse, seed, offset, maxq, maxk = torch.ops.aten._efficient_attention_forward(
            query, key, value, None, None, None, None, None, 0.0, 1,
            incoming is not None, scale=1.0, window_size=window)
        if incoming is None:
            output[:, :, first:last].copy_(part)
        else:
            go = incoming[:, :, first:last].float().contiguous()
            gq, gk, gv, _ = torch.ops.aten._efficient_attention_backward(
                go, query, key, value, None, part, None, None, maxq, maxk, lse,
                0.0, seed, offset, 1, False, scale=1.0, num_splits_key=1, window_size=window)
            dq[:, first:last].copy_(gq.transpose(1, 2))
            dk[:, kv:kv+1].add_(gk.sum(2).unsqueeze(1))
            dv[:, kv:kv+1].add_(gv.sum(2).unsqueeze(1))
    if incoming is None:
        return output
    return dq, dk.to(q.dtype), dv.to(q.dtype)


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit FP32 efficient-attention admission required')
    core = native.create(torch, enabled=True)
    ledger = dict(local_forward=0, global_forward=0, local_vjp=0, global_vjp=0)
    def operation(q, k, v, window, incoming=None):
        core.validate(q, k, v, incoming, window=window)
        with torch.no_grad():
            result = compute(torch, q, k, v, window, incoming)
        ledger[('local_' if window is not None else 'global_') + ('forward' if incoming is None else 'vjp')] += 1
        return result
    return SimpleNamespace(forward=lambda q,k,v,w: operation(q,k,v,w),
        vjp=lambda q,k,v,g,w: operation(q,k,v,w,g), validate=core.validate,
        flags=core.flags, ledger=ledger, numerical_qualified=False,
        candidate_arithmetic='FP32 efficient attention; scale1; causal type1/window1024; '
        'two-head partitions; FP32 GQA accumulation; BF16 output/input-gradient boundaries; '
        'explicit single key split for deterministic backward.')
