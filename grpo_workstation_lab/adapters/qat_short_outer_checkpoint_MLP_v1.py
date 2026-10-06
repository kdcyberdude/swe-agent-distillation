"""Default-off short MLP scope: keep outer decoder checkpoints, remove inner.

The caller supplies EVERY selected combined length, enters before the initial
forward, and exits only after backward. This leaf does not admit a runtime or
prove GPU capacity. The original whole long pipeline must be selected before
importing it. No weights, checkpoint flags, input-grad hooks or caches change.
"""
from contextlib import contextmanager
from functools import partial
import hashlib
from pathlib import Path
from types import CodeType, MethodType

import torch
from torch.utils.checkpoint import checkpoint
from torch.distributed.fsdp._fully_shard._fully_shard import FSDPModule, get_cls_to_fsdp_cls
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_utils import PreTrainedModel
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer, Gemma4TextMLP

import qat_chunked_activations_policy_v1 as chunked
import qat_recomputed_mlp_policy_v1 as recomputed

ENABLED_BY_DEFAULT = False
MAX_COMBINED = 8767
_ACTIVE = None
_CHUNK_FORWARD = chunked.ChunkedMLP.forward
_RECOMPUTED_FORWARD = recomputed.RecomputedMLP.forward
_MLP_FORWARD = Gemma4TextMLP.forward
_OUTER_CALL = GradientCheckpointingLayer.__call__
_INPUT_GRAD_CODE = next(value for value in PreTrainedModel.enable_input_require_grads.__code__.co_consts
    if isinstance(value, CodeType) and value.co_name == 'make_inputs_require_grads')
_SOURCE_PINS = {
    Path(recomputed.__file__): '441993369d1cc7748c9f1c290bdaeff39c9fe827dd8fb4ec726c73ca942a891b',
    Path(chunked.__file__): '777ac6402b2e6ddb7f8851eb8610a9facad40bb57b801a23a3a46d5cf130a222',
    Path(_MLP_FORWARD.__code__.co_filename): '299f43aa238020eee25c1c1acf9ffcf717c135320fc8e7b0dc7e9716688385b7',
    Path(_OUTER_CALL.__code__.co_filename): '81469b99e3f933ad78eaf5c90d401a95a02a5f569732c6ed2b7020daaed31953',
    Path(PreTrainedModel.enable_input_require_grads.__code__.co_filename):
        '38c2bd02ed7af229f54e2f02dae65663be7af29ed2c9498bd1c460cf60fbb62d',
    Path(get_cls_to_fsdp_cls.__code__.co_filename):
        '4536abc84dc343d83fb6f9c73272589772c17bacf340e83a5e071e24ff7b1c5e',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_layers(policy, complete_group_lengths):
    lengths = tuple(complete_group_lengths)
    require(lengths and all(type(value) is int and 0 < value <= MAX_COMBINED for value in lengths),
        'Every selected combined length must be supplied and short')
    require(torch.is_grad_enabled() and _ACTIVE is None, 'One grad-enabled whole backward scope required')
    for path, digest in _SOURCE_PINS.items():
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, 'Exact original checkpoint/math source required')
    require(chunked.TOKEN_CHUNK == 1024 and chunked.ChunkedMLP.forward is _CHUNK_FORWARD
        and recomputed.RecomputedMLP.forward is _RECOMPUTED_FORWARD and Gemma4TextMLP.forward is _MLP_FORWARD
        and Gemma4TextDecoderLayer.__call__ is _OUTER_CALL,
        'Original chunk, inner, numeric and outer function identities required')
    text = policy.text_model
    layers = tuple(text.layers)
    require(text.training and len(layers) == 60 and len({id(layer) for layer in layers}) == 60,
        'All60 distinct training decoder layers required')
    embedding = text.get_input_embeddings()
    handles = getattr(text, '_require_grads_hooks', ())
    require(any(getattr(embedding._forward_hooks.get(handle.id), '__code__', None) is _INPUT_GRAD_CODE
        for handle in handles), 'Retain the actual original embedding input-grad hook')
    for layer in layers:
        outer = getattr(layer, '_gradient_checkpointing_func', None)
        mlp = layer.mlp
        cls = type(layer)
        decoder_type = cls is Gemma4TextDecoderLayer or (cls is get_cls_to_fsdp_cls().get(Gemma4TextDecoderLayer)
            and cls.__name__ == 'FSDPGemma4TextDecoderLayer'
            and cls.__bases__ == (FSDPModule, Gemma4TextDecoderLayer) and cls.__call__ is _OUTER_CALL)
        require(decoder_type and layer.training and layer.gradient_checkpointing is True
            and type(outer) is partial and outer.func is checkpoint and not outer.args
            and outer.keywords == {'use_reentrant': False},
            'Every original decoder must retain its nonreentrant outer checkpoint')
        require(type(mlp) is recomputed.RecomputedMLP and mlp.training and 'forward' not in vars(mlp)
            and mlp._original_forward is _MLP_FORWARD and mlp.config.attention_dropout == 0
            and not any(isinstance(module, torch.nn.Dropout) and module.p != 0 for module in mlp.modules()),
            'Exact original RecomputedMLP numeric body and zero dropout required')
    require(len({id(layer.mlp) for layer in layers}) == 60, 'All60 distinct original MLP instances required')
    return layers, max(lengths)


@contextmanager
def short_outer_checkpoint_mlp_scope(policy, complete_group_lengths, *, enabled=ENABLED_BY_DEFAULT):
    """Fixed substitution in both initial forward AND every outer replay."""
    global _ACTIVE
    require(type(enabled) is bool, 'Explicit Boolean optional backend flag required')
    row = {'enabled': enabled, 'closed': False, 'all_original_forwards_restored': False}
    if not enabled:
        try:
            yield row
        finally:
            row.update(closed=True, all_original_forwards_restored=True)
        return
    layers, maximum = checked_layers(policy, complete_group_lengths)
    mlps = tuple(layer.mlp for layer in layers)
    installed = tuple(MethodType(_CHUNK_FORWARD, mlp) for mlp in mlps)
    row.update(layers=60, max_combined=maximum, token_chunk=1024)
    _ACTIVE = row
    try:
        for mlp, forward in zip(mlps, installed):
            mlp.forward = forward
        yield row
    finally:
        owned = all(vars(mlp).get('forward') is forward for mlp, forward in zip(mlps, installed))
        for mlp in mlps:
            del mlp.forward
        _ACTIVE = None
        row.update(closed=True, all_original_forwards_restored=all('forward' not in vars(mlp)
            and mlp.forward.__func__ is _RECOMPUTED_FORWARD for mlp in mlps))
        require(owned and row['all_original_forwards_restored'], 'Optional MLP binding ownership changed')
