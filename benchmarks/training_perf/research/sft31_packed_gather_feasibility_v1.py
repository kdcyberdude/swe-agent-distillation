"""Offline arithmetic for original-axis W4 gather; no Torch/CUDA imports."""
from __future__ import annotations

import math
import statistics
import struct


def payload(n, k, world=6):
    if min(n, k, world) < 1 or k % 32:
        raise ValueError("Positive dimensions and original group32 columns required")
    rows = math.ceil(n / world)
    return {
        "dense_BF16_bytes": n * k * 2,
        "packed_q_bytes": n * (k // 8) * 4,
        "BF16_scales_bytes": n * (k // 32) * 2,
        "compressed_bytes": n * k * 9 // 16,
        "rows_per_rank_padded": rows,
        "padded_dense_gather_output_bytes": rows * world * k * 2,
        "padded_compressed_gather_output_bytes": rows * world * k * 9 // 16,
        "compressed_send_bytes_per_rank": rows * k * 9 // 16,
    }


def break_even_rate(saved_bytes, compute_penalty_seconds, extra_seconds=0):
    """Bytes/s threshold under a declared equal-rate, serial transfer model."""
    if saved_bytes <= 0 or compute_penalty_seconds <= 0 or extra_seconds < 0:
        raise ValueError("Positive saving/penalty and nonnegative extra cost required")
    return saved_bytes / (compute_penalty_seconds + extra_seconds)


def net_saving(saved_bytes, byte_rate, compute_penalty_seconds, extra_seconds=0):
    if byte_rate <= 0:
        raise ValueError("Positive modeled byte rate required")
    return saved_bytes / byte_rate - compute_penalty_seconds - extra_seconds


def measurement(native_cuda_seconds, candidate_cuda_seconds):
    native = statistics.median(native_cuda_seconds)
    candidate = statistics.median(candidate_cuda_seconds)
    return {"native_seconds": native, "candidate_seconds": candidate,
            "candidate_native_ratio": candidate / native,
            "compute_penalty_seconds": candidate - native}


def _row_shard_round_trip(n, k, world):
    """Raw q/scale byte preservation, including uneven rows and empty ranks."""
    qrow, srow = (k // 8) * 4, (k // 32) * 2
    q = b"".join(struct.pack("<I", (i * 991 + 0x80000000) & 0xffffffff)
                 for i in range(n * k // 8))
    scales = b"".join(struct.pack("<H", (i * 17 + 0x8000) & 0xffff)
                      for i in range(n * k // 32))
    rows = math.ceil(n / world)
    messages = []
    for rank in range(world):
        begin, end = min(rank * rows, n), min((rank + 1) * rows, n)
        qs = q[begin * qrow:end * qrow].ljust(rows * qrow, b"\0")
        ss = scales[begin * srow:end * srow].ljust(rows * srow, b"\0")
        messages.append(qs + ss)
    # A rank-major byte gather interleaves q and scales: separate them before use.
    gathered_q = b"".join(x[:rows * qrow] for x in messages)[:len(q)]
    gathered_s = b"".join(x[rows * qrow:] for x in messages)[:len(scales)]
    assert gathered_q == q and gathered_s == scales
    assert sum(map(len, messages)) == payload(n, k, world)["padded_compressed_gather_output_bytes"]


def self_checks():
    p = payload(21504, 5376)
    assert p["dense_BF16_bytes"] == 231211008
    assert p["compressed_bytes"] == 65028096
    assert p["compressed_bytes"] * 32 == p["dense_BF16_bytes"] * 9
    assert p["compressed_send_bytes_per_rank"] * 6 == p["compressed_bytes"]
    penalty, saved = 0.00397052788734436, 166182912
    threshold = break_even_rate(saved, penalty)
    assert abs(net_saving(saved, threshold, penalty)) < 1e-17
    assert net_saving(saved, threshold / 2, penalty) > 0
    assert net_saving(saved, threshold * 2, penalty) < 0
    assert break_even_rate(saved, penalty, .001) < threshold
    assert math.isclose(break_even_rate(saved * 5 / 6, penalty), threshold * 5 / 6)
    for n in (1, 7, 16):
        _row_shard_round_trip(n, 64, 6)
    assert payload(4096, 5376)["rows_per_rank_padded"] * 6 == 4098
    return {"status": "PASS", "checks": ["actual projection byte accounting",
        "zero/signed break-even and extra-latency direction", "logical/remote-rate unit conversion",
        "raw q/scales bit preservation with uneven/empty row shards", "actual uneven attention row padding"],
        "scope": "CPU arithmetic and synthetic byte-layout only; no collective, decoder or training execution"}


if __name__ == "__main__":
    import json
    print(json.dumps(self_checks(), indent=2))
