"""Provisional native-style dual-BF16 attention with independent KV batches.

Uses BF16 bmm operands and FP32 outputs, FP32 probabilities, ordered per-head
KV reductions, and descending local FP32 carry. Batched GEMM reductions still
require numerical qualification. No framework/CUDA access at import.
"""
from contextlib import contextmanager
from types import SimpleNamespace

LENGTHS = (32078, 32101, 32140, 32142, 32157, 32212, 32768)


@contextmanager
def _empty_fill(torch, flags):
    if flags() != [True, False, False, False, False]:
        raise ValueError("Existing strict manual region must enclose the candidate")
    setting = torch.utils.deterministic
    incoming = bool(setting.fill_uninitialized_memory)
    try:
        setting.fill_uninitialized_memory = False
        if setting.fill_uninitialized_memory:
            raise RuntimeError("Scoped empty-fill disable failed")
        yield
        if setting.fill_uninitialized_memory or flags() != [True, False, False, False, False]:
            raise RuntimeError("Candidate changed the scoped policy")
    finally:
        setting.fill_uninitialized_memory = incoming


def blocks(length, window, reverse=False):
    tile = 256 if window is None else 1024
    rows = [(s, min(s + tile, length), 0 if window is None else max(0, s - window + 1))
            for s in range(0, length, tile)]
    return list(reversed(rows)) if reverse else rows


def _compute(torch, q, k, v, window, incoming=None, ledger=None, packing_ledger=None):
    total, dim = q.shape[2:]
    kv_heads = k.shape[1]
    groups = q.shape[1] // kv_heads
    batch_size = 2 if window is None else 4
    backward = incoming is not None
    phase = "backward" if backward else "forward"

    def count(key, n=1):
        if ledger is not None:
            ledger[key] += n

    def mm(a, b):
        result = torch.bmm(a, b, out_dtype=torch.float32)
        count(phase + "_mm")
        count("FP32_output_mm")
        count("BF16_input_mm")
        return result

    def pack(value):
        high = value.to(torch.bfloat16)
        low = (value - high.float()).to(torch.bfloat16)
        if packing_ledger is not None:
            packing_ledger[phase + "_pack_calls"] += 1
            packing_ledger[phase + "_packed_elements"] += value.numel()
        return high, low

    def product(high, low, value):
        return mm(high, value) + mm(low, value)

    if backward:
        dq = torch.empty_like(q)
        streaming = window is not None
        dk = torch.zeros_like(k, dtype=torch.bfloat16 if streaming else torch.float32)
        dv = torch.zeros_like(v, dtype=torch.bfloat16 if streaming else torch.float32)
        carryk = carryv = None
        carry_start = None
    else:
        out = torch.empty((1, total, q.shape[1], dim), device=q.device, dtype=q.dtype)

    for start, end, key_start in blocks(total, window, reverse=backward):
        length, nkeys = end - start, end - key_start
        qi = torch.arange(start, end, device=q.device)[:, None]
        ki = torch.arange(key_start, end, device=q.device)[None, :]
        mask = ki <= qi
        if window is not None:
            mask &= ki > qi - window
        if backward:
            if streaming:
                workk = torch.zeros((kv_heads, nkeys, dim), device=k.device, dtype=torch.float32)
                workv = torch.zeros_like(workk)
                if carryk is not None:
                    if carry_start + carryk.shape[1] != end or carry_start < key_start:
                        raise ValueError("Exact descending local carry key range")
                    offset = carry_start - key_start
                    workk[:, offset:offset + carryk.shape[1]].copy_(carryk)
                    workv[:, offset:offset + carryv.shape[1]].copy_(carryv)
                    del carryk, carryv
            else:
                workk, workv = dk[0, :, key_start:end], dv[0, :, key_start:end]
        batches = range(0, kv_heads, batch_size)
        if backward:
            batches = reversed(list(batches))
        for first in batches:
            last = min(kv_heads, first + batch_size)
            batch = last - first
            hfirst, hlast = first * groups, last * groups
            gq = q[0, hfirst:hlast, start:end].reshape(batch, groups * length, dim)
            gk = k[0, first:last, key_start:end]
            gv = v[0, first:last, key_start:end]
            p = mm(gq, gk.transpose(1, 2)).reshape(batch, groups, length, nkeys)
            p = p.masked_fill(~mask, -float("inf")).softmax(-1)
            if not backward:
                high, low = pack(p.reshape(batch, groups * length, nkeys))
                del p
                part = product(high, low, gv).reshape(batch * groups, length, dim)
                out[0, start:end, hfirst:hlast].copy_(part.transpose(0, 1))
                del high, low, part, gq, gk, gv
                continue
            go = incoming[0, start:end, hfirst:hlast].transpose(0, 1).reshape(batch, groups * length, dim)
            dp = mm(go, gv.transpose(1, 2)).reshape(batch, groups, length, nkeys)
            delta = (p * dp).sum(-1, keepdim=True)
            ds = p * (dp - delta)
            if start == 0:
                ds[:, :, 0].zero_()
                count("analytic_one_key_rows", batch * groups)
            dh, dl = pack(ds)
            del dp, delta, ds
            qpart = product(dh.reshape(batch, groups * length, nkeys),
                            dl.reshape(batch, groups * length, nkeys), gk)
            dq[0, hfirst:hlast, start:end].copy_(qpart.reshape(batch * groups, length, dim))
            ph, pl = pack(p)
            del p
            qheads = gq.reshape(batch, groups, length, dim)
            inheads = go.reshape(batch, groups, length, dim)
            # Each KV head has the original h0..groups-1 FP32 addition order.
            groupk = groupv = None
            for head in range(groups):
                pk = product(dh[:, head].transpose(1, 2), dl[:, head].transpose(1, 2), qheads[:, head])
                pv = product(ph[:, head].transpose(1, 2), pl[:, head].transpose(1, 2), inheads[:, head])
                if head == 0:
                    groupk, groupv = pk, pv
                else:
                    groupk, groupv = groupk + pk, groupv + pv
                    count("KV_group_adds", 2 * batch)
            workk[first:last].add_(groupk)
            workv[first:last].add_(groupv)
            count("outer_KV_adds", 2 * batch)
            del gq, gk, gv, go, dh, dl, qpart, ph, pl, qheads, inheads, groupk, groupv, pk, pv
        if backward and streaming:
            cut = start - key_start
            dk[0, :, start:end].copy_(workk[:, cut:])
            dv[0, :, start:end].copy_(workv[:, cut:])
            carryk, carryv = workk[:, :cut].clone(), workv[:, :cut].clone()
            carry_start = key_start
        if backward:
            del workk, workv
    if backward:
        return dq, dk if streaming else dk.to(k.dtype), dv if streaming else dv.to(v.dtype)
    return out


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError("Explicit batched attention admission required")
    try:
        from .large_sft_attention import create as native_create
    except ImportError:
        from large_sft_attention import create as native_create
    validator = native_create(torch, enabled=True)
    ledger = dict(forward_mm=0, backward_mm=0, FP32_output_mm=0,
                  BF16_input_mm=0, analytic_one_key_rows=0,
                  KV_group_adds=0, outer_KV_adds=0)
    packing_ledger = dict(forward_pack_calls=0, backward_pack_calls=0,
                          forward_packed_elements=0, backward_packed_elements=0)
    fused_ledger = dict(launches=0, elements=0)

    def forward(q, k, v, window):
        validator.validate(q, k, v, window=window)
        with _empty_fill(torch, validator.flags), torch.no_grad():
            return _compute(torch, q, k, v, window, ledger=ledger, packing_ledger=packing_ledger)

    def vjp(q, k, v, go, window):
        validator.validate(q, k, v, go, window)
        with _empty_fill(torch, validator.flags), torch.no_grad():
            return _compute(torch, q, k, v, window, go, ledger, packing_ledger)

    return SimpleNamespace(forward=forward, vjp=vjp, validate=validator.validate,
        flags=validator.flags, ledger=ledger, packing_ledger=packing_ledger,
        fused_ledger=fused_ledger, common_forward_changed=True,
        numerical_qualified=False, training_integration_ready=False, replicas=1)
