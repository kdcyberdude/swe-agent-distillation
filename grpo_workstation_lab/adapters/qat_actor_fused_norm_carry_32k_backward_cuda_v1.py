"""Synthetic full32k carry and terminal-norm backward on independent5090s."""

from types import FunctionType, SimpleNamespace
import qat_actor_fused_norm_residual_32k_backward_cuda_v1 as _scaffold

ROOT = _scaffold.ROOT
IDENT = 'BF16NORMCARRY32KBACKWARDGPU1'
UNIT = 'grpo-lab-bf16normcarry32kbackwardgpu1.service'
OUT = ROOT / 'grpo_workstation_lab/experiments' / IDENT
gate = FunctionType(_scaffold.gate.__code__,
                    {**_scaffold.gate.__globals__, 'IDENT': IDENT, 'UNIT': UNIT, 'OUT': OUT})
grad_metrics = _scaffold.grad_metrics


def one_case(tokens, width, device, *, terminal):
    import torch
    from torch.utils.checkpoint import checkpoint
    from qat_actor_fused_norm_carry_v1 import post_ff_with_carry, input_norm_with_carry
    from qat_actor_fused_norm_residual_v1 import pre_ff_fused
    from qat_full_update import activation_storage_context
    inputs = {name: torch.randn(1, tokens, width, device=device, dtype=torch.bfloat16,
                              requires_grad=True) for name in ('attention', 'residual', 'MLP_output')}
    names = ('post_attention_layernorm', 'post_feedforward_layernorm') if terminal else (
        'input_layernorm', 'post_attention_layernorm', 'pre_feedforward_layernorm', 'post_feedforward_layernorm')
    norms = {name: SimpleNamespace(eps=1e-6, with_scale=True,
        weight=torch.nn.Parameter((1+.125*torch.randn(width, device=device)).to(torch.bfloat16))) for name in names}
    scalar = torch.nn.Parameter(torch.full((1,), .875, device=device, dtype=torch.bfloat16), requires_grad=False)
    before = scalar.detach().clone()
    layer = SimpleNamespace(**norms, layer_idx=1, layer_scalar=scalar)
    a, r, m = (inputs[name] for name in ('attention', 'residual', 'MLP_output'))
    def body(x, y, z):
        hidden, stat, done = post_ff_with_carry(layer, x, y, z, emit_stat=not terminal,
                                               final_norm=norms.get('model_final_norm'))
        if terminal:
            if not done or stat is not None:
                raise RuntimeError('Terminal FP32 norm protocol differs')
            return hidden
        if done or stat.dtype != torch.float32 or stat.shape != (1, tokens, 1):
            raise RuntimeError('Explicit FP32 carry protocol differs')
        return input_norm_with_carry(layer, hidden, stat), stat
    if terminal:
        norms['model_final_norm'] = SimpleNamespace(eps=1e-6, with_scale=True,
            weight=torch.nn.Parameter((1+.125*torch.randn(width, device=device)).to(torch.bfloat16)))
    with activation_storage_context('cpu'):
        outputs = []
        result = checkpoint(body, a, r, m, use_reentrant=False, preserve_rng_state=False)
        if terminal:
            outputs.append(result)
            stat = None
        else:
            normalized, stat = result
            stat.retain_grad()
            outputs.extend((normalized, checkpoint(lambda x,y: pre_ff_fused(layer,x,y), a,r,
                           use_reentrant=False, preserve_rng_state=False)))
        loss = sum(part.float().square().mean() for output in outputs for part in output.split(1024, dim=1))
        if stat is not None:
            loss = loss + .001*stat.mean()
    finite = all(bool(torch.isfinite(part).all()) for output in outputs for part in output.split(1024, dim=1))
    output_BF16 = all(output.dtype == torch.bfloat16 for output in outputs)
    stat_metadata = {'shape': list(stat.shape), 'dtype': str(stat.dtype), 'requires_grad': stat.requires_grad} if stat is not None else None
    del outputs, result
    loss.backward()
    gradients = {name: grad_metrics(value.grad) for name,value in inputs.items()}
    weights = {name: {'finite': bool(torch.isfinite(norm.weight.grad).all()),
        'nonzero_values': int(torch.count_nonzero(norm.weight.grad)),
        'max_abs': norm.weight.grad.abs().max().item(), 'dtype': str(norm.weight.grad.dtype)} for name,norm in norms.items()}
    if stat is not None:
        stat_metadata['gradient'] = grad_metrics(stat.grad)
    sentinel = scalar.grad is None and torch.equal(scalar,before)
    if not (finite and output_BF16 and sentinel
            and all(g['finite'] and g['nonzero_values'] > 0 for g in gradients.values())
            and all(g['finite'] and g['nonzero_values'] > 0 for g in weights.values())
            and (stat is None or stat_metadata['gradient']['finite'] and stat_metadata['gradient']['nonzero_values'] > 0)):
        raise RuntimeError('Carry/terminal component failed finite/nonzero/stat/sentinel checks')
    return {'mode': 'terminal_FP32_numerator_and_variance' if terminal else 'carry_BF16_numerator_FP32_precast_variance',
        'sequence_tokens': tokens, 'hidden_size': width, 'input_gradients': gradients,
        'norm_weight_gradients': weights, 'row_stat': stat_metadata, 'forward_finite': finite,
        'outputs_BF16': output_BF16, 'frozen_layer_scalar_sentinel_unchanged': sentinel,
        'loss': loss.item(), 'inner_checkpoint_token_chunk': 1024, 'outer_checkpoint': True,
        'activation_storage': 'unchanged_pageable_save_on_cpu',
        'row_stat_gradient_loss_note': 'Next inputnorm uses the explicit statistic; additional .001*stat.mean exercises its returned-output gradient. Strict independent denominator adjoint already checked in frozen CPU helper proof.'}


def backward_case(tokens, hidden_size, device):
    import time
    import torch
    cases = []
    for terminal in (False, True):
        started = time.monotonic()
        result = one_case(tokens, hidden_size, device, terminal=terminal)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            result['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
            result['peak_metric_scope'] = 'Cumulative since original worker reset, preserving maximum across both phases'
        result['elapsed_seconds'] = time.monotonic()-started
        cases.append(result)
    return {'cases': cases, 'sequence_tokens': tokens, 'hidden_size': hidden_size,
            'cases_sequential_for_bounded_storage': True,
            'full_model_32k_backward_qualified': False, 'policy_numerical_qualified': False}


_scope = 'Full32768 synthetic carry and terminalnorm CUDA forward/backward only; no NCCL, fullpolicy, model or optimizer.'
_status = 'synthetic_norm_carry_terminal_full32k_component_backward_complete'
_old_scope = 'Full32768 synthetic decoderpair CUDA forward/backward only; no NCCL, fullpolicy, model or optimizer.'
_old_status = 'synthetic_decoder_norm_residual_full32k_component_backward_complete'
assert _old_scope in _scaffold.run.__code__.co_consts and _old_status in _scaffold.run.__code__.co_consts
_code = _scaffold.run.__code__.replace(co_consts=tuple(
    _scope if item == _old_scope else _status if item == _old_status else item
    for item in _scaffold.run.__code__.co_consts))
run = FunctionType(_code, {**_scaffold.__dict__, **globals()})


if __name__ == '__main__':
    run()
