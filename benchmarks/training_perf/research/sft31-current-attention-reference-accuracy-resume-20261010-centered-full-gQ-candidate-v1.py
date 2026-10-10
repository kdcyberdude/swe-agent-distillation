"""Default-off manual-P centered gQ diagnostic; not a native full-VJP replacement."""
import torch
import triton
import triton.language as tl


@triton.jit
def _components(k, v, pivot_k, pivot_v, incoming, probability):
    # Both differences precede their products/reductions. Never use dot-then-subtract.
    dk = k - pivot_k[None, :]
    dv = v - pivot_v[None, :]
    e = tl.sum(dv * incoming[None, :], axis=1)
    a = probability * e
    return tl.sum(a, axis=0), tl.sum(a[:, None] * dk, axis=0), tl.sum(probability[:, None] * dk, axis=0)


@triton.jit
def _centered(P, Pivot, K, V, DO, Out, Q: tl.constexpr, N: tl.constexpr,
              D: tl.constexpr, START: tl.constexpr, SCALE: tl.constexpr,
              BLOCK: tl.constexpr):
    row = tl.program_id(0)
    query = row % Q
    dimension = tl.arange(0, D)
    # Native accumulated gK/gV are retained elsewhere. Only this gQ row is zero.
    if START + query == 0:
        tl.store(Out + row * D + dimension, tl.full((D,), 0, tl.float32))
    else:
        pivot = tl.load(Pivot + row)
        pk = tl.load(K + pivot * D + dimension)
        pv = tl.load(V + pivot * D + dimension)
        incoming = tl.load(DO + row * D + dimension)
        t = tl.full((), 0, tl.float32)
        a_k = tl.full((D,), 0, tl.float32)
        p_k = tl.full((D,), 0, tl.float32)
        for begin in tl.range(0, N, BLOCK, num_stages=1, disable_licm=True):
            keys = begin + tl.arange(0, BLOCK)
            valid = (keys < N) & (keys <= START + query)
            p = tl.load(P + row * N + keys, mask=valid, other=0)
            k = tl.load(K + keys[:, None] * D + dimension[None, :], mask=valid[:, None], other=0)
            v = tl.load(V + keys[:, None] * D + dimension[None, :], mask=valid[:, None], other=0)
            block_t, block_a_k, block_p_k = _components(k, v, pk, pv, incoming, p)
            t += block_t
            a_k += block_a_k
            p_k += block_p_k
        tl.store(Out + row * D + dimension, (a_k - t * p_k) * SCALE)


def centered_gQ(q, k, v, incoming, start, scale):
    assert q.shape[0:2] == (1, 4) and q.shape[3] == 512
    assert k.shape == v.shape == (1, 1, start + q.shape[2], 512)
    assert incoming.shape == q.shape and q.dtype == incoming.dtype == torch.bfloat16
    assert k.dtype == v.dtype == torch.float32 and start in (0, 1024) and scale == 1.0
    Q, N = q.shape[2], k.shape[2]
    assert (start, Q, N) in ((0, 1024, 1024), (1024, 900, 1924))
    # New manual-P arithmetic cohort, while the caller retains original source strides.
    q32 = q.detach().float().contiguous().reshape(4, Q, 512)
    k32 = k.detach().reshape(N, 512).contiguous()
    v32 = v.detach().reshape(N, 512).contiguous()
    do32 = incoming.detach().float().contiguous().reshape(4, Q, 512)
    logits = q32.matmul(k32.T) * scale
    allowed = torch.arange(N, device=q.device)[None, :] <= start + torch.arange(Q, device=q.device)[:, None]
    logits.masked_fill_(~allowed[None, :, :], -torch.inf)
    probability = logits.softmax(-1).contiguous()
    # torch.argmax returns the first maximum index; no renormalization is applied.
    pivot = probability.argmax(-1).contiguous()
    output = torch.empty_like(q32)
    kernel = _centered[(4 * Q,)](probability, pivot, k32, v32, do32, output,
        Q, N, 512, start, scale, 32, num_warps=8, num_stages=1, enable_fp_fusion=False)
    footprint = dict(registers_per_thread=kernel.n_regs, spill_slots=kernel.n_spills,
                     shared_bytes=kernel.metadata.shared, warps=kernel.metadata.num_warps,
                     source_live_tile_elements=32 * 512, explicit_global_difference_bytes=0)
    # Compilation/hardware register allocation is unknown until this actual launch.
    assert kernel.n_spills == 0 and kernel.n_regs <= 255, 'Reject spilling or invalid register allocation'
    return output.reshape(1, 4, Q, 512), footprint, probability.sum(-1)
