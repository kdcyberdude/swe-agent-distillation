"""Known-segment projection geometry candidate, preserving frozen helpers V1/V2.

Logical prompt metadata is source-bound; physical actor prefill batch geometry
is not proved. Candidate prompt calls use M1024 (or smaller full prompt), decode
calls use padded M8. No scores, IDs, objective, LoRA formula or fixed-weight VJP change.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import functools
import hashlib
import json
from pathlib import Path
from types import MethodType

import torch
from torch.utils.checkpoint import checkpoint

import qat_actor_native_marlin_linear_v1 as native
from qat_recomputed_mlp_policy_v1 import RecomputedMLP
from qat_recomputed_qv_norm_policy_v1 import RecomputedLoRA

_CONTEXT = ContextVar('native_marlin_segment_geometry_v3', default=None)
_COUNTS = {'prompt_native_calls': 0, 'generated_M8_calls': 0, 'padded_generated_rows': 0, 'padded_prompt_rows': 0,
    'known_sequence_matches': 0, 'unknown_sequence_rejections': 0,
    'last_input_tokens': 0, 'last_sequence_tokens': 0, 'maximum_projection_offset': 0}
require = native.require


def token_fingerprint(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


@contextmanager
def geometry_scope(metadata, offset):
    require(isinstance(offset, int) and 0 <= offset < metadata['sequence_tokens'], 'Exact scalar projection offset required')
    token = _CONTEXT.set((metadata, offset))
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def _scoped_call(function, metadata, offset, *args, **kwargs):
    with geometry_scope(metadata, offset):
        return function(*args, **kwargs)


def _captured_checkpoint(original, metadata, function, *args, **kwargs):
    return original(_scoped_call, function, metadata, 0, *args, **kwargs)


def _geometry_policy_forward(self, input_ids, *args, **kwargs):
    require(input_ids.ndim == 2 and input_ids.shape[0] == 1 and input_ids.dtype == torch.long,
        'Exact one-sequence integer token input required')
    fingerprint = token_fingerprint(input_ids.detach().cpu().reshape(-1).tolist())
    if fingerprint not in self._native_geometry_registry:
        _COUNTS['unknown_sequence_rejections'] += 1
    require(fingerprint in self._native_geometry_registry, 'Unknown token sequence: no geometry fallback allowed')
    metadata = self._native_geometry_registry[fingerprint]
    require(input_ids.shape[1] == metadata['sequence_tokens'], 'Source-bound sequence length differs')
    _COUNTS['known_sequence_matches'] += 1
    _COUNTS['last_input_tokens'] = metadata['input_tokens']
    _COUNTS['last_sequence_tokens'] = metadata['sequence_tokens']
    for layer in self.text_model.layers:
        original = getattr(layer, '_gradient_checkpointing_func', None)
        if original is not None:
            original = getattr(original, '_native_geometry_original', original)
            bound = functools.partial(_captured_checkpoint, original, metadata)
            bound._native_geometry_original = original
            layer._gradient_checkpointing_func = bound
    with geometry_scope(metadata, 0):
        return self._native_geometry_original_forward(input_ids, *args, **kwargs)


def _geometry_chunk_forward(self, inputs):
    active = _CONTEXT.get()
    require(active is not None, 'Explicit checkpoint segment geometry missing')
    metadata, offset = active
    pieces = []
    for index, part in enumerate(inputs.split(1024, dim=-2)):
        chunk_offset = offset + index * 1024
        if torch.is_grad_enabled() and (type(self) is RecomputedLoRA or part.requires_grad):
            value = checkpoint(_scoped_call, self._original_forward, metadata, chunk_offset,
                self, part, use_reentrant=False, preserve_rng_state=False)
        else:
            value = _scoped_call(self._original_forward, metadata, chunk_offset, self, part)
        pieces.append(value)
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-2)


def _geometry_native_forward(inputs, spec, metadata, offset):
    require(inputs.ndim == 3 and inputs.shape[0] == 1,
        'Exact sequence-aligned frozen projection required')
    rows = inputs.shape[1]
    require(offset + rows <= metadata['sequence_tokens'], 'Projection rows exceed exact segment context')
    _COUNTS['maximum_projection_offset'] = max(_COUNTS['maximum_projection_offset'], offset)
    prompt_rows = min(rows, max(0, metadata['input_tokens'] - offset))
    target = min(1024, metadata['input_tokens'])
    require(target > 0, 'Known prompt prefix must be nonempty')
    pieces = []
    for part in inputs[:, :prompt_rows].split(target, dim=1):
        count = part.shape[1]
        if not count: continue
        if count < target:
            part = torch.cat((part, part.new_zeros((1, target - count, part.shape[-1]))), dim=1)
            _COUNTS['padded_prompt_rows'] += target - count
        value = native._native_forward(part, spec)
        pieces.append(value[:, :count]); _COUNTS['prompt_native_calls'] += 1
    for part in inputs[:, prompt_rows:].split(8, dim=1):
        count = part.shape[1]
        if not count: continue
        if count < 8:
            part = torch.cat((part, part.new_zeros((1, 8 - count, part.shape[-1]))), dim=1)
            _COUNTS['padded_generated_rows'] += 8 - count
        pieces.append(native._native_forward(part, spec)[:, :count])
        _COUNTS['generated_M8_calls'] += 1
    require(bool(pieces), 'Empty projection sequence is not permitted')
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)


class GeometryNativeMarlinFixedBase(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, dense_weight, spec, metadata, offset):
        require(not dense_weight.requires_grad and dense_weight.dtype == torch.bfloat16
            and inputs.dtype == torch.bfloat16 and tuple(dense_weight.shape) == tuple(spec['shape']),
            'Exact frozen effective BF16 geometry base required')
        if ctx.needs_input_grad[0]: ctx.save_for_backward(dense_weight)
        return _geometry_native_forward(inputs, spec, metadata, offset)

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]: return None, None, None, None, None
        (weight,) = ctx.saved_tensors
        require(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False,
            'Dense BF16 input VJP requires the frozen False reduction control')
        grad_input = grad_output.reshape(-1, weight.shape[0]).matmul(weight)
        return grad_input.reshape(*grad_output.shape[:-1], weight.shape[1]), None, None, None, None


def _geometry_native_linear_forward(self, inputs):
    active = _CONTEXT.get()
    require(active is not None and self.bias is None, 'Native projection needs source-bound segment geometry/no bias')
    metadata, offset = active
    return GeometryNativeMarlinFixedBase.apply(inputs, self.weight, self._actor_native_marlin_spec, metadata, offset)


def geometry_readout():
    return {**_COUNTS, 'context_active': _CONTEXT.get() is not None,
        'prompt_M_candidate': 1024, 'generated_M': 8,
        'physical_actor_prefill_M_proved': False, 'native_cache': native.cache_readout()}


def bind_native_marlin_capacity_context(policy):
    """Explicitly admit only the unchanged proven capacity12 token generator."""
    require(hasattr(policy, '_native_geometry_registry') and policy.config.bos_token_id == 2,
        'Existing exact native geometry policy/capacity BOS required')
    ids = [index % 256 + 42 for index in range(32768)]; ids[0] = 2
    for values in (ids, ids[:-1]):
        fingerprint = token_fingerprint(values)
        require(fingerprint not in policy._native_geometry_registry, 'Capacity context already present or collides with genuine source')
        policy._native_geometry_registry[fingerprint] = {'input_ids_sha256': fingerprint,
            'input_tokens': 16384, 'sequence_tokens': len(values), 'scope': 'explicit_synthetic_capacity32768'}
    return policy


def select_native_marlin_geometry(policy, base, registry_path):
    require(Path(base).resolve() == native.BASE.resolve()
        and all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters()),
        'Geometry selector must run on exact BF16 meta policy before FSDP')
    registry = json.loads(Path(registry_path).read_text())
    for relative, digest in registry['source_sha256'].items():
        require(hashlib.sha256((native.ROOT / relative).read_bytes()).hexdigest() == digest,
            'Frozen segment registry source changed: ' + relative)
    lookup = {}
    for row in registry['rows']:
        key = row['input_ids_sha256']
        require(key not in lookup and 0 < row['input_tokens'] <= row['sequence_tokens'] <= 32768,
            'Ambiguous or invalid known segment metadata')
        lookup[key] = dict(row)
    require(len(lookup) == 262, 'Exact130 full/trim segments and two known padding variants required')
    keys = tuple(policy.state_dict()); parameters = {n: id(p) for n, p in policy.named_parameters()}
    modules = {n: id(m) for n, m in policy.named_modules()}
    hooked = 0; loras = 0; mlps = 0
    for module in policy.modules():
        if hasattr(module, '_actor_native_marlin_spec'):
            module.forward = MethodType(_geometry_native_linear_forward, module); hooked += 1
        if type(module) in (RecomputedLoRA, RecomputedMLP):
            module.forward = MethodType(_geometry_chunk_forward, module)
            loras += type(module) is RecomputedLoRA; mlps += type(module) is RecomputedMLP
    require((hooked, loras, mlps) == (410, 110, 60), 'Exact native linear/qv/MLP geometry topology required')
    policy._native_geometry_registry = lookup
    policy._native_geometry_original_forward = policy.forward
    policy.forward = MethodType(_geometry_policy_forward, policy)
    require(keys == tuple(policy.state_dict()) and parameters == {n: id(p) for n, p in policy.named_parameters()}
        and modules == {n: id(m) for n, m in policy.named_modules()}, 'Geometry selector changed module/parameter/key identities')
    return policy
