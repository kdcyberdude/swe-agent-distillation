"""Synthetic full32k QK/RoPE component backward on three independent5090s."""

import os
from pathlib import Path
import time
import traceback
from types import FunctionType, SimpleNamespace

import actor_compiled_qknorm_rope_cuda_v1 as previous

ROOT = previous.ROOT
IDENT = 'BF16QKROPE32KBACKWARDGPU1'
UNIT = 'grpo-lab-bf16qkrope32kbackwardgpu1.service'
OUT = ROOT / 'grpo_workstation_lab/experiments' / IDENT
gate = FunctionType(previous.gate.__code__, {**previous.__dict__, 'IDENT': IDENT, 'UNIT': UNIT, 'OUT': OUT})


def position_cos_sin(tokens, dim, device):
    import torch
    pairs = dim // 2 if dim == 256 else dim // 8
    theta = 10000. if dim == 256 else 1000000.
    inv = 1. / theta ** (torch.arange(0, 2*pairs, 2, device=device, dtype=torch.float32) / dim)
    if pairs < dim//2:
        inv = torch.cat((inv, torch.zeros(dim//2-pairs, device=device)))
    angles = torch.arange(tokens, device=device, dtype=torch.float32)[:, None] * inv[None]
    return (torch.cat((angles.cos(), angles.cos()), -1)[None].to(torch.bfloat16),
            torch.cat((angles.sin(), angles.sin()), -1)[None].to(torch.bfloat16))


def grad_metrics(grad):
    import torch
    finite, nonzero, maximum = True, 0, 0.
    for part in grad.split(1024, dim=1):
        finite = finite and bool(torch.isfinite(part).all())
        nonzero += int(torch.count_nonzero(part))
        maximum = max(maximum, part.abs().max().item())
    return {'finite': finite, 'nonzero_values': nonzero, 'max_abs': maximum,
            'dtype': str(grad.dtype), 'shape': list(grad.shape)}


def backward_case(tokens, heads, dim, device):
    import torch
    from torch.utils.checkpoint import checkpoint
    from qat_actor_aligned_qk_rope_v1 import fused_qk_norm_rope
    from qat_full_update import activation_storage_context
    inputs = torch.randn(1, tokens, heads, dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.nn.Parameter((1+.125*torch.randn(dim, device=device)).to(torch.bfloat16))
    sentinel = torch.nn.Parameter(torch.tensor([1., -2., 3.], device=device, dtype=torch.bfloat16), requires_grad=False)
    before = sentinel.detach().clone()
    norm = SimpleNamespace(weight=weight, eps=1e-6, with_scale=True)
    cos, sin = position_cos_sin(tokens, dim, device)
    with activation_storage_context('cpu'):
        output = checkpoint(lambda x: fused_qk_norm_rope(x, norm, cos, sin), inputs,
                            use_reentrant=False, preserve_rng_state=False)
        loss = sum(part.float().square().mean() for part in output.split(1024, dim=1))
    forward_finite = all(bool(torch.isfinite(part).all()) for part in output.split(1024, dim=1))
    loss.backward()
    input_gradient = grad_metrics(inputs.grad)
    weight_gradient = {'finite': bool(torch.isfinite(weight.grad).all()),
                       'nonzero_values': int(torch.count_nonzero(weight.grad)),
                       'max_abs': weight.grad.abs().max().item(), 'dtype': str(weight.grad.dtype)}
    sentinel_unchanged = sentinel.grad is None and torch.equal(sentinel, before)
    if not (forward_finite and input_gradient['finite'] and input_gradient['nonzero_values'] > 0
            and weight_gradient['finite'] and weight_gradient['nonzero_values'] > 0 and sentinel_unchanged):
        raise RuntimeError('Synthetic QK/RoPE backward failed finite/nonzero/frozen-sentinel checks')
    return {'head_dim': dim, 'head_count': heads, 'sequence_tokens': tokens,
            'input_shape': list(inputs.shape), 'output_dtype': str(output.dtype), 'forward_finite': forward_finite,
            'input_gradient': input_gradient, 'weight_gradient': weight_gradient,
            'frozen_sentinel_unchanged': sentinel_unchanged, 'loss': loss.item(),
            'rope_type': 'default' if dim == 256 else 'proportional_partial.25',
            'inner_checkpoint_token_chunk': 1024, 'outer_checkpoint': True,
            'activation_storage': 'unchanged_pageable_save_on_cpu'}


def run():
    manifest = gate()
    import torch
    import qat_load_probe as identities
    from learner_suffix_discriminator_v2 import atomic_new_json
    expected = [identities.EXPECTED_GPUS[index] for index in (0, 1, 5)]
    assertion = FunctionType(identities.assert_rank_gpu_identity.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected})
    verify = FunctionType(identities.verify_rank_gpu.__code__,
        {**identities.__dict__, 'EXPECTED_GPUS': expected, 'assert_rank_gpu_identity': assertion})
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    identity = verify(rank)
    if torch.cuda.device_count() != 3 or manifest['resource_request']['gpu_uuids'] != [row[1] for row in expected]:
        raise RuntimeError('Exact three5090 UUIDs required')
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'optimizer_steps': 0, 'optimizer_admission': False, 'model_weights_read': False,
        'full_model_loaded': False, 'full_model_32k_backward_qualified': False,
        'policy_numerical_qualified': False, 'input_provenance': 'synthetic_BF16_seed41_plus_rank',
        'scope': 'Full32768 synthetic component CUDA forward/backward only; no NCCL, full policy, model or optimizer.'}
    atomic_new_json(OUT / f'rank_{rank}_started.json', metadata)
    started = time.monotonic()
    try:
        torch.manual_seed(41+rank)
        cases = []
        for dim in (256, 512):
            torch.cuda.reset_peak_memory_stats(rank)
            result = backward_case(32768, 32, dim, torch.device('cuda', rank))
            torch.cuda.synchronize(rank)
            result['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated(rank)
            result['elapsed_seconds'] = time.monotonic()-started
            cases.append(result)
            atomic_new_json(OUT / f'rank_{rank}_head_{dim}.json', {**metadata, **result})
        atomic_new_json(OUT / f'rank_{rank}_result.json', {**metadata,
            'status': 'synthetic_QK_RoPE_full32k_component_backward_complete', 'cases': cases,
            'elapsed_seconds': time.monotonic()-started,
            'peak_cuda_allocated_bytes': max(row['peak_cuda_allocated_bytes'] for row in cases)})
    except Exception:
        atomic_new_json(OUT / f'rank_{rank}_failure.json', {**metadata, 'error': traceback.format_exc(limit=40)})
        raise


if __name__ == '__main__':
    run()
