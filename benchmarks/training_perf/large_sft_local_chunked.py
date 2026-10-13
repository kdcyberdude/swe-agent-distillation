"""Provisional query-chunked deterministic local FlashAttention candidate.

No CUDA work occurs at import. Chunk VJPs return represented BF16 partial KV
 gradients, accumulated in FP32 and cast once; new numerical qualification is
required before training admission.
"""
from types import SimpleNamespace

CHUNK_SIZE = 4096
WINDOW = 1024


def chunks(length, chunk_size=CHUNK_SIZE):
    """Yield query start/end and key start for bottom-right causal alignment."""
    if length < 1 or chunk_size < 1:
        raise ValueError("Positive sequence length and chunk size required")
    for start in range(0, length, chunk_size):
        end = min(length, start + chunk_size)
        yield start, end, max(0, start - WINDOW + 1)


def _chunk(torch, q, k, v, incoming=None):
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    lq, lk = q.shape[1], k.shape[1]
    out, lse, seed, offset, _ = torch.ops.aten._flash_attention_forward(
        q, k, v, None, None, lq, lk, 0.0, True, False,
        scale=1.0, window_size_left=WINDOW - 1, window_size_right=0)
    if incoming is None:
        return out
    gradients = torch.ops.aten._flash_attention_backward(
        incoming, q, k, v, out, lse, None, None, lq, lk, 0.0,
        True, seed, offset, scale=1.0,
        window_size_left=WINDOW - 1, window_size_right=0)
    return tuple(t.transpose(1, 2) for t in gradients)


def _forward(torch, q, k, v, chunk_size=CHUNK_SIZE):
    length = q.shape[2]
    out = torch.empty((q.shape[0], length, q.shape[1], q.shape[3]),
                      device=q.device, dtype=q.dtype)
    for start, end, key_start in chunks(length, chunk_size):
        out[:, start:end].copy_(_chunk(torch, q[:, :, start:end],
                                     k[:, :, key_start:end], v[:, :, key_start:end]))
    return out


def _vjp(torch, q, k, v, incoming, chunk_size=CHUNK_SIZE):
    dq = torch.empty_like(q)
    dk = torch.zeros_like(k, dtype=torch.float32)
    dv = torch.zeros_like(v, dtype=torch.float32)
    for start, end, key_start in chunks(q.shape[2], chunk_size):
        gradients = _chunk(torch, q[:, :, start:end], k[:, :, key_start:end],
                           v[:, :, key_start:end], incoming[:, start:end])
        dq[:, :, start:end].copy_(gradients[0])
        dk[:, :, key_start:end].add_(gradients[1])
        dv[:, :, key_start:end].add_(gradients[2])
        del gradients
    return dq, dk.to(k.dtype), dv.to(v.dtype)


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError("Explicit chunked local attention admission required")
    try:
        from .large_sft_attention import create as native_create
    except ImportError:
        from large_sft_attention import create as native_create
    native = native_create(torch, enabled=True)
    ledger = dict(local_forward=0, local_backward=0, fused_forward_calls=0,
                  fused_backward_calls=0, backward_recomputed_forwards=0)

    def validate(q, k, v, go=None, window=WINDOW):
        if window != WINDOW:
            raise ValueError("Chunked candidate supports only local window1024")
        return native.validate(q, k, v, go, window)

    def forward(q, k, v, window=WINDOW):
        length, _, _ = validate(q, k, v, window=window)
        with torch.no_grad():
            out = _forward(torch, q, k, v)
        ledger["local_forward"] += 1
        ledger["fused_forward_calls"] += (length + CHUNK_SIZE - 1) // CHUNK_SIZE
        return out

    def vjp(q, k, v, go, window=WINDOW):
        length, _, _ = validate(q, k, v, go, window)
        with torch.no_grad():
            gradients = _vjp(torch, q, k, v, go)
        count = (length + CHUNK_SIZE - 1) // CHUNK_SIZE
        ledger["local_backward"] += 1
        ledger["fused_forward_calls"] += count
        ledger["fused_backward_calls"] += count
        ledger["backward_recomputed_forwards"] += count
        return gradients

    return SimpleNamespace(forward=forward, vjp=vjp, validate=validate,
        flags=native.flags, ledger=ledger, chunk_size=CHUNK_SIZE,
        common_forward_changed=True, numerical_qualified=False,
        training_integration_ready=False, replicas=1)
