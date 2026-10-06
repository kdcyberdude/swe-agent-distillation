"""Inactive bounded decoder arithmetic candidate supported by actor kernels0/2."""

import ast
import inspect
import textwrap
from types import MethodType

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm, Gemma4TextDecoderLayer

TOKEN_CHUNK = 1024


def fp32_rms(inputs, norm):
    value = inputs.float()
    return value * torch.rsqrt(value.square().mean(-1, keepdim=True)+norm.eps) * norm.weight.float()


def pre_ff_chunk(layer, attention, residual):
    combined = fp32_rms(attention, layer.post_attention_layernorm) + residual.float()
    return fp32_rms(combined, layer.pre_feedforward_layernorm).to(attention.dtype)


def post_ff_chunk(layer, attention, residual, mlp):
    # The actual second fused kernel recomputes this sum instead of keeping
    # a full-width FP32 residual across the MLP. Match its addition order.
    combined = fp32_rms(attention, layer.post_attention_layernorm) + residual.float()
    result = fp32_rms(mlp, layer.post_feedforward_layernorm) + combined
    return (result * layer.layer_scalar.float()).to(mlp.dtype)


def pre_ff_fused(layer, attention, residual):
    pieces = []
    for a, r in zip(attention.split(TOKEN_CHUNK, dim=-2), residual.split(TOKEN_CHUNK, dim=-2)):
        pieces.append(checkpoint(pre_ff_chunk, layer, a, r, use_reentrant=False, preserve_rng_state=False)
                      if torch.is_grad_enabled() else pre_ff_chunk(layer, a, r))
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-2)


def post_ff_fused(layer, attention, residual, mlp):
    pieces = []
    for a, r, m in zip(attention.split(TOKEN_CHUNK, dim=-2), residual.split(TOKEN_CHUNK, dim=-2),
                       mlp.split(TOKEN_CHUNK, dim=-2)):
        pieces.append(checkpoint(post_ff_chunk, layer, a, r, m, use_reentrant=False, preserve_rng_state=False)
                      if torch.is_grad_enabled() else post_ff_chunk(layer, a, r, m))
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-2)


def decoder_ast_binding():
    original = Gemma4TextDecoderLayer.forward
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    function = tree.body[0]
    expected_first = ast.parse('''hidden_states = self.post_attention_layernorm(hidden_states)
hidden_states = residual + hidden_states
residual = hidden_states
hidden_states = self.pre_feedforward_layernorm(hidden_states)''').body
    expected_second = ast.parse('''hidden_states = self.post_feedforward_layernorm(hidden_states)
hidden_states = residual + hidden_states''').body
    same = lambda a, b: ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)
    if (len(function.body) != 14 or not all(same(a, b) for a, b in zip(function.body[3:7], expected_first))
            or not all(same(a, b) for a, b in zip(function.body[9:11], expected_second))
            or not same(function.body[12], ast.parse('hidden_states *= self.layer_scalar').body[0])):
        raise ValueError('Exact installed decoder norm/residual/scalar AST required')
    first = ast.parse('''_actor_attention_output = hidden_states
hidden_states = _actor_pre_ff(self, _actor_attention_output, residual)''').body
    last = ast.parse('hidden_states = _actor_post_ff(self, _actor_attention_output, residual, hidden_states)').body
    # All other statements, branches, arguments and interfaces remain original.
    function.body = function.body[:3] + first + function.body[7:9] + function.body[11:12] + last + function.body[13:]
    scope = {**original.__globals__, '_actor_pre_ff': pre_ff_fused, '_actor_post_ff': post_ff_fused}
    local = {}
    exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), scope, local)
    bound = local['forward']
    bound.__defaults__, bound.__kwdefaults__ = original.__defaults__, original.__kwdefaults__
    bound.__annotations__ = original.__annotations__.copy()
    bound.__name__, bound.__qualname__, bound.__module__, bound.__doc__ = (
        original.__name__, original.__qualname__, original.__module__, original.__doc__)
    return bound


actor_fused_decoder_forward = decoder_ast_binding()


def select_actor_fused_norm_residual(policy):
    for layer in policy.text_model.layers:
        if (type(layer) is not Gemma4TextDecoderLayer or layer.forward.__func__ is not Gemma4TextDecoderLayer.forward
                or layer.enable_moe_block or layer.hidden_size_per_layer_input
                or layer.layer_scalar.numel() != 1):
            raise ValueError('Unchanged dense Gemma4 decoder without per-layer inputs required')
        for name in ('post_attention_layernorm', 'pre_feedforward_layernorm', 'post_feedforward_layernorm'):
            norm = getattr(layer, name)
            if not isinstance(norm, Gemma4RMSNorm) or not norm.with_scale or norm.eps != 1e-6:
                raise ValueError('Actual direct-scale Gemma4 decoder norms required')
    for layer in policy.text_model.layers:
        layer.forward = MethodType(actor_fused_decoder_forward, layer)
    return policy
