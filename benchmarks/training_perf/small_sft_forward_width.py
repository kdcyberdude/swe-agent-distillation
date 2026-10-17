"""Bounded contraction-width screen for the existing BF16/F32 D512 primal."""
from functools import lru_cache
import importlib.util
from pathlib import Path

CONFIGS = {'r32_m64_w8': (64, 32, 8), 'r128_m64_w8': (64, 128, 8),
           'r32_m32_w8': (32, 32, 8), 'r128_m32_w8': (32, 128, 8)}


@lru_cache(maxsize=1)
def native():
    path = Path(__file__).parent / 'research/small_sft50_bf16_stream_forward.py'
    spec = importlib.util.spec_from_file_location('forward_width_native', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source():
    return native().SOURCE


def forward(torch, query, key, value, *, case):
    if case not in CONFIGS:
        raise ValueError('Explicit bounded contraction-width case required')
    if (query.ndim != 4 or query.shape[0] != 1 or query.shape[2:] != (8, 512)
            or key.shape != query.shape or value.shape != query.shape
            or not 0 < query.shape[1] <= 32768
            or any(t.dtype != torch.bfloat16 or t.device != query.device
                   or t.stride(-1) != 1 for t in (query, key, value))):
        raise ValueError('Fixed BF16 BSHD8 D512 contract required')
    rows, contraction, warps = CONFIGS[case]
    length = query.shape[1]
    output = torch.empty((1, length, 8, 512), device=query.device, dtype=torch.bfloat16)
    lse = torch.empty((1, 8, length), device=query.device, dtype=torch.float32)
    launch = native().kernel()[((length + rows - 1) // rows, 8)](
        query, key, value, output, lse, length,
        *query.stride()[1:3], *key.stride()[1:3], *value.stride()[1:3],
        rows, 64, contraction, num_warps=warps, num_stages=1, enable_fp_fusion=False)
    return output, lse, launch
