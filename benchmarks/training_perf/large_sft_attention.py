"""Explicit opt-in fused attention for the unpadded 31B SFT workload.

Local D256 uses PyTorch's FlashAttention window primitive; global D512 uses
memory-efficient attention one KV group at a time. Both compute scale-one
causal attention on represented BF16 inputs. This changes arithmetic from the
retained two-term probability contraction and requires numerical qualification.
No framework import, CUDA access, or model mutation occurs at module import.
"""
from types import SimpleNamespace

LENGTHS = (32078, 32101, 32140, 32142, 32157, 32212, 32768)


def backend_for(dimension, window):
    if (dimension, window) == (256, 1024):
        return "flash_window"
    if (dimension, window) == (512, None):
        return "efficient_causal"
    raise ValueError("Only local D256/window1024 and global D512/causal attention")


def _flash(torch, q, k, v, incoming=None):
    # ATen takes sequence-major tensors. An inclusive 1023-key left distance
    # implements key > query-1024, including the current token.
    q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
    length = q.shape[1]
    output, lse, seed, offset, _ = torch.ops.aten._flash_attention_forward(
        q, k, v, None, None, length, length, 0.0, True, False,
        scale=1.0, window_size_left=1023, window_size_right=0)
    if incoming is None:
        return output
    gradients = torch.ops.aten._flash_attention_backward(
        incoming, q, k, v, output, lse, None, None, length, length,
        0.0, True, seed, offset, scale=1.0,
        window_size_left=1023, window_size_right=0)
    return tuple(gradient.transpose(1, 2) for gradient in gradients)


def _efficient(torch, q, k, v, incoming=None):
    # One original KV head serves eight Q heads. Bound replication to this
    # group; never allocate a 32K-square bias or the full replicated KV set.
    heads = q.shape[1]
    q = q.transpose(1, 2)
    k, v = (tensor.expand(-1, heads, -1, -1).transpose(1, 2).contiguous()
            for tensor in (k, v))
    output, lse, seed, offset, max_q, max_k = (
        torch.ops.aten._efficient_attention_forward(
            q, k, v, None, None, None, None, None, 0.0, 1, True,
            scale=1.0))
    if incoming is None:
        return output
    dq, dk, dv, _ = torch.ops.aten._efficient_attention_backward(
        incoming, q, k, v, None, output, None, None, max_q, max_k,
        lse, 0.0, seed, offset, 1, False, scale=1.0,
        num_splits_key=1, shared_storage_dqdkdv=False)
    # The backend returns each head's BF16 gradient. Sum those represented
    # values in FP32 before casting once to the original shared KV dtype.
    return (dq.transpose(1, 2),
            dk.float().sum(2, keepdim=True).to(k.dtype).transpose(1, 2),
            dv.float().sum(2, keepdim=True).to(v.dtype).transpose(1, 2))


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError("Explicit fused 31B attention admission required")
    ledger = dict(local_forward=0, local_backward=0,
                  global_forward=0, global_backward=0,
                  fused_forward_calls=0, fused_backward_calls=0,
                  backward_recomputed_forwards=0)
    # Compatibility fields distinguish this core from the old BF16 dual-pack
    # implementation; their zeros are counts, not numerical qualification.
    packing_ledger = dict(forward_pack_calls=0, backward_pack_calls=0,
                          forward_packed_elements=0, backward_packed_elements=0)
    fused_ledger = dict(launches=0, elements=0)

    def flags():
        return [torch.are_deterministic_algorithms_enabled(),
                torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction]

    def validate(q, k, v, go=None, window=None):
        if q.ndim != 4 or tuple(q.shape[:2]) != (1, 32) or not 1 <= q.shape[2] <= 32768:
            raise ValueError("One unpadded document with 32 query heads and at most32768 tokens")
        length, dimension = q.shape[2:]
        backend = backend_for(dimension, window)
        kv_heads, groups = (16, 2) if backend == "flash_window" else (4, 8)
        if tuple(k.shape) != (1, kv_heads, length, dimension) or v.shape != k.shape:
            raise ValueError("Original local16:32 or global4:32 KV grouping")
        tensors = (q, k, v) if go is None else (q, k, v, go)
        if any(t.dtype != torch.bfloat16 or t.device.type != "cuda"
               or t.device != q.device or t.stride(-1) != 1 for t in tensors):
            raise ValueError("Same-device CUDA BF16 tensors with contiguous head dimension")
        if go is not None and tuple(go.shape) != (1, length, 32, dimension):
            raise ValueError("Incoming gradient must use B,T,H,D layout")
        if any(flags()[2:]):
            raise ValueError("TF32 and reduced-precision matmul reductions must remain disabled")
        return length, dimension, groups

    def forward(q, k, v, window):
        length, dimension, groups = validate(q, k, v, window=window)
        with torch.no_grad():
            if window is not None:
                result = _flash(torch, q, k, v)
                ledger["local_forward"] += 1
                count = 1
            else:
                result = torch.empty((1, length, 32, dimension), device=q.device, dtype=q.dtype)
                for head in range(4):
                    result[:, :, head*groups:(head+1)*groups].copy_(_efficient(
                        torch, q[:, head*groups:(head+1)*groups],
                        k[:, head:head+1], v[:, head:head+1]))
                ledger["global_forward"] += 1
                count = 4
        ledger["fused_forward_calls"] += count
        return result

    def vjp(q, k, v, go, window):
        _, _, groups = validate(q, k, v, go, window)
        # These explicit native backward calls work inside a custom Function's
        # grad-disabled backward and never retain a layer's attention graph.
        with torch.no_grad():
            if window is not None:
                result = _flash(torch, q, k, v, go)
                ledger["local_backward"] += 1
                count = 1
            else:
                dq, dk, dv = (torch.empty_like(tensor) for tensor in (q, k, v))
                for head in range(4):
                    first, last = head*groups, (head+1)*groups
                    gradients = _efficient(torch, q[:, first:last], k[:, head:head+1],
                                           v[:, head:head+1], go[:, :, first:last])
                    dq[:, first:last].copy_(gradients[0])
                    dk[:, head:head+1].copy_(gradients[1])
                    dv[:, head:head+1].copy_(gradients[2])
                    del gradients
                result = dq, dk, dv
                ledger["global_backward"] += 1
                count = 4
        ledger["fused_forward_calls"] += count
        ledger["backward_recomputed_forwards"] += count
        ledger["fused_backward_calls"] += count
        return result

    return SimpleNamespace(forward=forward, vjp=vjp, validate=validate, flags=flags,
        ledger=ledger, packing_ledger=packing_ledger, fused_ledger=fused_ledger,
        common_forward_changed=True, training_integration_ready=False,
        numerical_qualified=False, replicas=1)
