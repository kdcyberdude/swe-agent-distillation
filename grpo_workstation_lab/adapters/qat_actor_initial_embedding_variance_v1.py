"""Add bounded initial embedding row stats to the frozen explicit-carry candidate."""

import ast
from types import FunctionType, MethodType
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
import qat_actor_fused_norm_carry_v1 as _carry

TOKEN_CHUNK = 1024


def initial_embedding_variance(model, input_ids):
    if input_ids is None:
        return None
    embedding = model.embed_tokens
    if embedding.weight.dtype != torch.bfloat16 or embedding.weight.requires_grad or input_ids.ndim != 2:
        raise ValueError('Frozen BF16 embedding and batched token IDs required')
    scale = embedding.embed_scale.to(embedding.weight.dtype).float()
    parts = []
    for ids in input_ids.split(TOKEN_CHUNK, dim=-1):
        unrounded = F.embedding(ids, embedding.weight, embedding.padding_idx).float() * scale
        parts.append(unrounded.square().mean(-1, keepdim=True))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-2)


def initial_input_norm(layer, hidden, mean_square):
    if mean_square is None:
        return _carry.input_norm_with_carry(layer, hidden, None)
    if (layer.layer_idx != 0 or mean_square.shape != hidden.shape[:-1]+(1,)
            or mean_square.dtype != torch.float32 or mean_square.device != hidden.device):
        raise ValueError('Layer0 explicit FP32 embedding stat required')
    pieces = []
    for h, v in zip(hidden.split(TOKEN_CHUNK, dim=-2), mean_square.split(TOKEN_CHUNK, dim=-2)):
        pieces.append(checkpoint(_carry.input_norm_chunk, layer, h, v, use_reentrant=False, preserve_rng_state=False)
                      if torch.is_grad_enabled() else _carry.input_norm_chunk(layer, h, v))
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-2)


def initial_compile_binding(original, tree, additions):
    initial = [node for node in tree.body[0].body if isinstance(node, ast.Assign)
               and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
               and node.targets[0].id == '_actor_mean_square']
    if len(initial) != 1 or not isinstance(initial[0].value, ast.Constant) or initial[0].value.value is not None:
        raise ValueError('Exact frozen initial local stat=None required')
    initial[0].value = ast.parse('_actor_initial_stat(self, input_ids)', mode='eval').body
    return _carry.compile_binding(original, tree, {**additions, '_actor_initial_stat': initial_embedding_variance})


initial_model_forward = FunctionType(_carry.model_binding.__code__,
    {**_carry.__dict__, 'compile_binding': initial_compile_binding})()


def select_actor_initial_embedding_variance(policy):
    model, layer = policy.text_model, policy.text_model.layers[0]
    forward = layer.forward.__func__
    if (model.forward.__func__ is not _carry.carry_model_forward
            or forward.__code__ is not _carry.carry_decoder_forward.__code__
            or forward.__globals__.get('_actor_input_norm') is not _carry.input_norm_with_carry
            or layer.layer_idx != 0 or len(model.layers) != 60
            or model.embed_tokens.weight.dtype != torch.bfloat16 or model.embed_tokens.weight.requires_grad
            or model.embed_tokens.embed_scale.numel() != 1):
        raise ValueError('Unchanged frozen carry policy with original frozen BF16 embedding required')
    bound = FunctionType(forward.__code__, {**forward.__globals__, '_actor_input_norm': initial_input_norm},
                         forward.__name__, forward.__defaults__, forward.__closure__)
    bound.__kwdefaults__, bound.__annotations__ = forward.__kwdefaults__, forward.__annotations__
    layer.forward = MethodType(bound, layer)
    model.forward = MethodType(initial_model_forward, model)
    return policy
