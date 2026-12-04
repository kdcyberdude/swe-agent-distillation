"""Exactly one marked native natural32K global primal for hardware diagnosis."""
import argparse
import hashlib
import json
import os
from pathlib import Path


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--capture', type=Path, required=True)
    a = p.parse_args()
    from gpu_queue import UUIDS
    if os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != list(UUIDS):
        raise ValueError('Exact exclusive canonical all0-5 mapping required')
    meta = json.loads((a.capture/'metadata.json').read_text())
    fixture = a.capture/'operands.safetensors'
    if hashlib.sha256(fixture.read_bytes()).hexdigest() != meta['sha256']:
        raise ValueError('Pinned actual represented global34 operands required')
    import torch
    from safetensors import safe_open
    from small_sft_forward_resources import native
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.cuda.set_device(2)
    prop = torch.cuda.get_device_properties(2)
    if (str(prop.uuid).lower().removeprefix('gpu-') != UUIDS[2].lower().removeprefix('gpu-')
            or torch.cuda.get_device_capability(2) != (8, 9)):
        raise ValueError('Physical2 SM89 required; GPU6 excluded')
    torch.cuda.set_per_process_memory_fraction(12*2**30/prop.total_memory, 2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with safe_open(fixture, framework='pt', device='cpu') as file:
        q, k, v = [file.get_tensor(name).to('cuda').transpose(1, 2).contiguous()
                   for name in ('query', 'key', 'value')]
    if q.shape != (1, 32140, 8, 512) or k.shape != v.shape or k.shape[2] != 1:
        raise ValueError('Original actual naturalT32140 Q8/KV1 D512 shape required')
    k, v = k.expand_as(q), v.expand_as(q)
    provider = native()
    for _ in range(3):
        y, lse = provider.forward(torch, q, k, v, tile=64, columns=64, warps=8)
    torch.cuda.synchronize()
    with torch.cuda.nvtx.range('small_sft62_native_global_primal'):
        y, lse = provider.forward(torch, q, k, v, tile=64, columns=64, warps=8)
        torch.cuda.synchronize()
    finite = bool(torch.isfinite(y).all() & torch.isfinite(lse).all())
    stats = torch.cuda.memory_stats(2)
    if not finite or stats['num_alloc_retries'] or stats['num_ooms'] or stats['reserved_bytes.all.peak'] > 12*2**30:
        raise ValueError('Original finite output/12GiB/noOOM gate failed')
    (a.output/'worker.json').write_text(json.dumps(dict(passed=True, physical_device=2,
        fixture_sha256=meta['sha256'], kernel_source_sha256=hashlib.sha256(provider.SOURCE.encode()).hexdigest(),
        marked_calls=1, warm_calls=3, allocator={key:stats[key] for key in
            ('reserved_bytes.all.peak', 'num_alloc_retries', 'num_ooms')},
        scope='One native original full natural32140 global-forward kernel, hardware diagnosis only. No model weights, backward, training timing, usefulMFU or quality claim.'), indent=2)+'\n')
