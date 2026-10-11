"""One explicitly enabled single-GPU32768 FW/VJP fit probe; no training claim."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', action='store_true')
    p.add_argument('--scope', choices=('local', 'global'), default='global')
    p.add_argument('--gpu-uuid')
    args = p.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_calls":0}'); return
    if not args.gpu_uuid or os.environ.get('CUDA_VISIBLE_DEVICES') != args.gpu_uuid or ',' in args.gpu_uuid:
        raise ValueError('Root must lease one exact GPU UUID and export it before startup')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise ValueError('Original deterministic cuBLAS workspace environment')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('180s operation deadline')))
    signal.alarm(180)
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    assert torch.cuda.device_count() == 1
    cap = 12 * 2**30
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
    path = Path(__file__).with_name('sft31-32k-context-resume-20261011-attention-candidate-v1.py')
    spec = importlib.util.spec_from_file_location('held_32k_attention', path)
    candidate = importlib.util.module_from_spec(spec); spec.loader.exec_module(candidate)
    core = candidate.create(torch, enabled=True)
    dim, kv, window = (512, 4, None) if args.scope == 'global' else (256, 16, 1024)
    gen = torch.Generator(device='cuda').manual_seed(32768)
    def operand(heads):
        # Match the real token-major projection's transposed layout.
        return torch.randn((1, 32768, heads, dim), dtype=torch.bfloat16,
            device='cuda', generator=gen).mul_(0.03125).transpose(1, 2)
    q, k, v = operand(32), operand(kv), operand(kv)
    go = torch.randn((1, 32768, 32, dim), dtype=torch.bfloat16, device='cuda', generator=gen).mul_(0.03125)
    torch.cuda.synchronize(); began = time.monotonic()
    with torch.no_grad():
        y = core.forward(q, k, v, window)
        torch.cuda.synchronize(); forward_seconds = time.monotonic() - began
        def finite(x, token_dim):
            # Bound diagnostic temporary instead of allocating another full plane.
            return all(bool(torch.isfinite(part).all().item()) for part in x.split(256, dim=token_dim))
        assert finite(y, 1)
        del y
        began_backward = time.monotonic()
        gradients = core.vjp(q, k, v, go, window)
        torch.cuda.synchronize(); backward_seconds = time.monotonic() - began_backward
        assert all(finite(x, 2) for x in gradients)
    report = dict(schema='actual32768_attention_fit_v1', passed=True, scope=args.scope, T=32768,
        Q_heads=32, KV_heads=kv, head_dim=dim, window=window, dtype='bfloat16',
        global_query_chunk=256, local_query_chunk=1024,
        forward_seconds=forward_seconds, backward_seconds=backward_seconds,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        allocator_cap_bytes=cap, graph=False, training_bound=False, synthetic_represented_inputs=True,
        numerical_qualified=False, training_quality_qualified=False, performance_promoted=False,
        ledger=core.ledger, packing_ledger=core.packing_ledger, fused_ledger=core.fused_ledger)
    assert report['peak_reserved_bytes'] <= cap
    signal.alarm(0)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
