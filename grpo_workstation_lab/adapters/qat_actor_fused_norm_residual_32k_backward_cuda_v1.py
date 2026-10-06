"""Synthetic full32k decoder norm/residual pair backward on independent5090s."""

import os
from pathlib import Path
import time
import traceback
from types import FunctionType, SimpleNamespace

import actor_compiled_qknorm_rope_cuda_v1 as previous

ROOT = previous.ROOT
IDENT = 'BF16DECODERNORM32KBACKWARDGPU1'
UNIT = 'grpo-lab-bf16decodernorm32kbackwardgpu1.service'
OUT = ROOT / 'grpo_workstation_lab/experiments' / IDENT
gate = FunctionType(previous.gate.__code__, {**previous.__dict__, 'IDENT': IDENT, 'UNIT': UNIT, 'OUT': OUT})


def grad_metrics(grad):
    import torch
    finite, nonzero, maximum = True, 0, 0.
    for part in grad.split(1024, dim=1):
        finite = finite and bool(torch.isfinite(part).all())
        nonzero += int(torch.count_nonzero(part))
        maximum = max(maximum, part.abs().max().item())
    return {'finite': finite, 'nonzero_values': nonzero, 'max_abs': maximum,
            'dtype': str(grad.dtype), 'shape': list(grad.shape)}


def backward_case(tokens, hidden_size, device):
    import torch
    from torch.utils.checkpoint import checkpoint
    from qat_actor_fused_norm_residual_v1 import pre_ff_fused, post_ff_fused
    from qat_full_update import activation_storage_context
    inputs = {name: torch.randn(1, tokens, hidden_size, device=device, dtype=torch.bfloat16,
                               requires_grad=True) for name in ('attention', 'residual', 'MLP_output')}
    norms = {name: SimpleNamespace(eps=1e-6, with_scale=True,
        weight=torch.nn.Parameter((1+.125*torch.randn(hidden_size, device=device)).to(torch.bfloat16)))
        for name in ('post_attention_layernorm', 'pre_feedforward_layernorm', 'post_feedforward_layernorm')}
    scalar = torch.nn.Parameter(torch.ones(1, device=device, dtype=torch.bfloat16), requires_grad=False)
    before = scalar.detach().clone()
    layer = SimpleNamespace(**norms, layer_scalar=scalar)
    a, r, m = (inputs[name] for name in ('attention', 'residual', 'MLP_output'))
    with activation_storage_context('cpu'):
        pre = checkpoint(lambda x,y: pre_ff_fused(layer,x,y), a,r,
                         use_reentrant=False,preserve_rng_state=False)
        post = checkpoint(lambda x,y,z: post_ff_fused(layer,x,y,z), a,r,m,
                          use_reentrant=False,preserve_rng_state=False)
        loss = sum(part.float().square().mean() for result in (pre,post)
                   for part in result.split(1024,dim=1))
    forward_finite = all(bool(torch.isfinite(part).all()) for result in (pre,post)
                         for part in result.split(1024,dim=1))
    output_BF16 = pre.dtype == post.dtype == torch.bfloat16
    del pre,post
    loss.backward()
    gradients = {name: grad_metrics(value.grad) for name,value in inputs.items()}
    weight_gradients = {name: {'finite': bool(torch.isfinite(norm.weight.grad).all()),
        'nonzero_values': int(torch.count_nonzero(norm.weight.grad)),
        'max_abs': norm.weight.grad.abs().max().item(), 'dtype': str(norm.weight.grad.dtype)}
        for name,norm in norms.items()}
    scalar_unchanged = scalar.grad is None and torch.equal(scalar,before)
    if not (forward_finite and output_BF16 and scalar_unchanged
            and all(g['finite'] and g['nonzero_values']>0 for g in gradients.values())
            and all(g['finite'] and g['nonzero_values']>0 for g in weight_gradients.values())):
        raise RuntimeError('Synthetic decoder pair failed finite/nonzero/frozen-scalar checks')
    return {'sequence_tokens': tokens, 'hidden_size': hidden_size,
        'input_shapes': {name:list(value.shape) for name,value in inputs.items()},
        'forward_finite': forward_finite, 'outputs_BF16': output_BF16,
        'input_gradients': gradients, 'norm_weight_gradients': weight_gradients,
        'frozen_layer_scalar_sentinel_unchanged': scalar_unchanged,'loss':loss.item(),
        'inner_checkpoint_token_chunk':1024,'outer_checkpoints':True,
        'activation_storage':'unchanged_pageable_save_on_cpu',
        'MLP_output_provenance':'independent_synthetic_BF16_tensor_no_MLP_model_or_weights'}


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
        'policy_numerical_qualified': False, 'input_provenance': 'synthetic_BF16_seed49_plus_rank',
        'scope': 'Full32768 synthetic decoderpair CUDA forward/backward only; no NCCL, fullpolicy, model or optimizer.'}
    atomic_new_json(OUT / f'rank_{rank}_started.json', metadata)
    started = time.monotonic()
    try:
        torch.manual_seed(49+rank)
        torch.cuda.reset_peak_memory_stats(rank)
        result = backward_case(32768,5376,torch.device('cuda',rank))
        torch.cuda.synchronize(rank)
        atomic_new_json(OUT / f'rank_{rank}_result.json',{**metadata,**result,
            'status':'synthetic_decoder_norm_residual_full32k_component_backward_complete',
            'elapsed_seconds':time.monotonic()-started,
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank)})
    except Exception:
        atomic_new_json(OUT / f'rank_{rank}_failure.json', {**metadata, 'error': traceback.format_exc(limit=40)})
        raise


if __name__ == '__main__':
    run()
