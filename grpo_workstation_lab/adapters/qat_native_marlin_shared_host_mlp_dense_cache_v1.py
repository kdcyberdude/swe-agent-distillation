"""Unwired lazy MLP-only dense staging cache; no caller or release-hook changes.

Caller must qualify immutable sealed CPU backing and retain its owner. A backing
digest identifies that contract; this leaf does not prove OS immutability. CPU
devices are supported for tiny fixtures only. GPU retained-byte counters describe
owned tensors, not allocator peaks or tensors borrowed by an in-flight matmul.
"""
import ast
import copy
import hashlib
from pathlib import Path
import re

import torch

import qat_native_marlin_shared_host_dense_vjp_v1 as shared

SHARED_SOURCE_SHA = 'df766319e2fba589b6bf15cc06a51ea8580a89d300fab4c4def512204ba09952'
if hashlib.sha256(Path(shared.__file__).read_bytes()).hexdigest() != SHARED_SOURCE_SHA:
    raise ValueError('Exact original shared-host NativeVJP required')

# Three physical [21504,5376]/[5376,21504] BF16 operands in the actual plan.
MLP_DENSE_LIMIT_BYTES = 693633024
_MLP = re.compile(r'model\.language_model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def copy_dense_operand(weight, device):
    return weight.to(device=device, non_blocking=False)


def free_device_bytes(device):
    return torch.cuda.mem_get_info(device)[0] if device.type == 'cuda' else MLP_DENSE_LIMIT_BYTES


class MLPDenseCache:
    def __init__(self, backing_identity, cap_bytes=MLP_DENSE_LIMIT_BYTES):
        require(isinstance(backing_identity, str) and re.fullmatch('[0-9a-f]{64}', backing_identity),
            'Canonical immutable backing SHA256 identity required')
        require(type(cap_bytes) is int and 0 < cap_bytes <= MLP_DENSE_LIMIT_BYTES,
            'Only a tightened cap below the actual three-operand bound is allowed')
        self.backing_identity, self.cap_bytes = backing_identity, cap_bytes
        self._device = self._layer = None
        self._items = {}
        self.retained_bytes = self.peak_retained_bytes = 0
        self.copy_calls = self.copied_operand_bytes = self.hits = 0
        self.layer_changes = self.clear_calls = 0

    def clear(self):
        self._items.clear()
        self._device = self._layer = None
        self.retained_bytes = 0
        self.clear_calls += 1

    def empty(self):
        return not self._items and self.retained_bytes == 0 and self._layer is None and self._device is None

    def readout(self):
        return {'retained_bytes': self.retained_bytes, 'peak_retained_bytes': self.peak_retained_bytes,
            'entries': len(self._items), 'active_layer': self._layer,
            'active_device': None if self._device is None else str(self._device),
            'cap_bytes': self.cap_bytes, 'copy_calls': self.copy_calls,
            'copied_operand_bytes': self.copied_operand_bytes, 'hits': self.hits,
            'layer_changes': self.layer_changes, 'clear_calls': self.clear_calls}

    def stage(self, weight, spec, device):
        shared.require_cpu_dense(weight)
        device = torch.device(device)
        require(device.type == 'cpu' and device.index is None or
            device.type == 'cuda' and device.index is not None, 'Explicit current CUDA device or CPU fixture required')
        match = _MLP.fullmatch(spec['stem'])
        require(match is not None and type(spec['layer']) is int and 0 <= spec['layer'] < 60
            and match[1] == str(spec['layer']) and tuple(spec['shape']) == tuple(weight.shape),
            'Only one original full MLP operand with exact layer/shape is cacheable')
        require(self._device is None or self._device == device, 'Clear before changing the current device')
        if self._layer is not None and self._layer != spec['layer']:
            self.clear()  # Drop all preceding cache-owned operands before staging another layer.
            self.layer_changes += 1
        identity = (self.backing_identity, str(device), spec['layer'], spec['stem'], tuple(spec['shape']),
            spec['path'], tuple(spec['checkpoint_stat']), tuple(spec['group_stems']),
            tuple(spec['group_shape']), tuple(spec['output_slice']), str(weight.dtype), tuple(weight.stride()),
            weight.untyped_storage()._cdata, weight.storage_offset(), weight._version)
        item = self._items.get(spec['stem'])
        if item is not None:
            require(item[0] == identity, 'Immutable operand identity changed within the current layer')
            self.hits += 1
            return item[1]
        size = weight.numel() * weight.element_size()
        require(self.retained_bytes + size <= self.cap_bytes, 'MLP dense cache hard byte cap exceeded')
        available = free_device_bytes(device)
        require(type(available) is int and available >= size, 'Insufficient free device bytes for this full operand')
        value = copy_dense_operand(weight, device)
        require(value.device == device and value.dtype == torch.bfloat16 and not value.requires_grad
            and value.is_contiguous() and tuple(value.shape) == tuple(weight.shape),
            'Staging must preserve the full contiguous BF16 operand on the current device')
        self._items[spec['stem']] = (identity, value)
        self._device, self._layer = device, spec['layer']
        self.retained_bytes += size
        self.peak_retained_bytes = max(self.peak_retained_bytes, self.retained_bytes)
        self.copy_calls += 1
        self.copied_operand_bytes += size
        return value


def make_mlp_cached_native_vjp(cache):
    """Return an isolated autograd class; ctx holds CPU weight and exact spec only.

    The caller owns explicit clear calls at original norm release landmarks,
    profiler/factory finally and before comparison/Step. RecomputedMLP has no
    custom backward to wrap. No hooks or original imported aliases are changed.
    """
    require(isinstance(cache, MLPDenseCache), 'Explicit caller-owned MLP cache required')

    def staged(weight, grad_output, spec):
        if _MLP.fullmatch(spec['stem']) is None:
            return shared.stage_dense_operand(weight, grad_output)
        shared.native.require(grad_output.dtype == torch.bfloat16,
            'Original BF16 input-VJP cotangent required')
        return cache.stage(weight, spec, grad_output.device)

    tree = copy.deepcopy(shared._backward_tree)
    changes = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'stage_dense_operand':
            node.func.id = '_cached_stage'
            node.args.append(ast.Attribute(value=ast.Name(id='ctx', ctx=ast.Load()),
                attr='_mlp_dense_spec', ctx=ast.Load()))
            changes += 1
    require(changes == 1, 'Only the original full-operand staging lookup may change')
    scope = {**shared._scope, '_cached_stage': staged}
    exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), scope)

    class CachedNativeVJP(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs, dense_weight, spec, prepared_provider):
            ctx._mlp_dense_spec = copy.deepcopy(spec)
            return shared.SharedHostDenseNativeMarlinVJP.forward(
                ctx, inputs, dense_weight, spec, prepared_provider)

        backward = staticmethod(scope['_shared_backward'])

    return CachedNativeVJP
