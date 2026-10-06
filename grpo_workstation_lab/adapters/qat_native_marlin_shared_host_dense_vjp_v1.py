"""Unwired native-forward/full-dense-VJP prototype; no shared backing creator.

The caller must own one immutable CPU dense and prepared-q/scales backing, keep
it alive through every saved tensor, and qualify its exact bytes independently.
Saved-tensor hooks may bypass version checks: requires_grad=False is not an OS
readonly guarantee. No private whole CPU cache or reusable GPU staging arena is
created here. Every backward stages a full operand, so repeated 1024-token
checkpoint chunks may add substantial H2D cost. Actual memory/speed is unearned.
"""
import ast
import hashlib
import inspect
from pathlib import Path
import textwrap
from types import FunctionType

import torch

import qat_actor_native_marlin_linear_v4 as native

ORIGINAL_SOURCE_SHA = '4e70883495c32790a758035be44cff823f366e6e5fa2f41498c6d57dab467022'
if hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest() != ORIGINAL_SOURCE_SHA:
    raise ValueError('Exact original NativeMarlin source required')


def require_cpu_dense(weight):
    native.require(isinstance(weight, torch.Tensor) and weight.device.type == 'cpu' and not weight.is_meta
        and weight.dtype == torch.bfloat16 and weight.ndim == 2
        and min(weight.shape) > 0 and not weight.requires_grad and weight.is_leaf and weight.is_contiguous(),
        'Frozen contiguous CPU BF16 full dense operand required')


def stage_dense_operand(weight, grad_output):
    require_cpu_dense(weight)
    native.require(grad_output.dtype == torch.bfloat16
        and grad_output.device.type in ('cpu', 'cuda'), 'BF16 input-VJP cotangent required')
    # Blocking copy, current stream, fresh allocator-managed tensor. No GPU
    # tensor is put in ctx or reused across asynchronous consumers.
    return weight.to(device=grad_output.device, non_blocking=False)


def shared_native_prepared(spec, device, prepared_provider):
    """The provider supplies verified immutable ORIGINAL prepared CPU bytes.

    This interface does not prove sharing/readonly/source identity or create a
    provider. It deliberately reuses the native cache that original norms clear.
    """
    native.require(callable(prepared_provider) and device.type == 'cuda'
        and device.index is not None, 'Actual CUDA device and prepared provider required')
    native.require(native.checkpoint_stat(spec['path']) == spec['checkpoint_stat'],
        'Immutable native checkpoint stat changed')
    native.require(not native._CPU_CACHE and native._METRICS['CPU_prepared_bytes'] == 0,
        'Shared provider cannot retain a private packed CPU cache')
    key = (spec['path'], spec['group_stems'], spec['group_shape'])
    cache = native._GPU_CACHE.get(device.index)
    if cache is not None and cache['layer'] == spec['layer'] and key in cache['items']:
        return cache['items'][key]
    del cache
    native._current_layer(device.index, spec['layer'])
    prepared = prepared_provider(spec)
    native.require(isinstance(prepared, tuple) and len(prepared) == 2,
        'Exact shared prepared q/scales pair required')
    q, scales = prepared
    n, k = spec['group_shape']
    native.require(isinstance(q, torch.Tensor) and isinstance(scales, torch.Tensor)
        and q.device.type == scales.device.type == 'cpu'
        and not q.is_meta and not scales.is_meta and q.dtype == torch.int32
        and scales.dtype == torch.bfloat16 and not scales.requires_grad
        and q.is_contiguous() and scales.is_contiguous()
        and q.numel() == n * k // 8 and scales.numel() == n * k // 32,
        'Original full prepared CPU q/scales dtype/layout/count required')
    return native._cache_current_layer(device.index, spec['layer'], key,
        (q.to(device), scales.to(device)))


def shared_native_forward(inputs, spec, prepared_provider):
    # The numeric function, atomic-reduce guard, workspace and output slice are
    # the exact original code. Only its prepared-storage lookup is substituted.
    forward = FunctionType(native._native_forward.__code__, {**native.__dict__,
        '_native_prepared': lambda selected, device: shared_native_prepared(
            selected, device, prepared_provider)}, argdefs=native._native_forward.__defaults__)
    return forward(inputs, spec)


_forward_tree = ast.parse(textwrap.dedent(inspect.getsource(native.NativeMarlinFixedBase.forward)))
_forward_tree.body[0].decorator_list = []
_forward_tree.body[0].name = '_shared_forward'
_forward_tree.body[0].args.args.append(ast.arg(arg='prepared_provider'))
_forward_tree.body[0].body.insert(0, ast.parse('require_cpu_dense(dense_weight)').body[0])
_forward_changes = 0
for _node in ast.walk(_forward_tree):
    if isinstance(_node, ast.Call) and isinstance(_node.func, ast.Name) and _node.func.id == '_native_forward':
        _node.func.id = 'shared_native_forward'
        _node.args.append(ast.Name(id='prepared_provider', ctx=ast.Load()))
        _forward_changes += 1
if _forward_changes != 1:
    raise ValueError('Exact original native forward boundary changed')

_backward_tree = ast.parse(textwrap.dedent(inspect.getsource(native.NativeMarlinFixedBase.backward)))
_backward_tree.body[0].decorator_list = []
_backward_tree.body[0].name = '_shared_backward'
_staging_changes = _return_changes = 0
for _index, _node in enumerate(_backward_tree.body[0].body):
    if isinstance(_node, ast.Assign) and ast.unparse(_node.targets[0]) == 'grad_input':
        _backward_tree.body[0].body.insert(_index,
            ast.parse('weight = stage_dense_operand(weight, grad_output)').body[0])
        _staging_changes += 1
        break
for _node in ast.walk(_backward_tree):
    if isinstance(_node, ast.Return):
        if not isinstance(_node.value, ast.Tuple) or len(_node.value.elts) != 3:
            raise ValueError('Original three-input VJP return changed')
        _node.value.elts.append(ast.Constant(value=None))
        _return_changes += 1
if (_staging_changes, _return_changes) != (1, 2):
    raise ValueError('Only one full operand staging and fourth-input None allowed')

_scope = {**native.__dict__, **globals()}
exec(compile(ast.fix_missing_locations(_forward_tree), __file__, 'exec'), _scope)
exec(compile(ast.fix_missing_locations(_backward_tree), __file__, 'exec'), _scope)


class SharedHostDenseNativeMarlinVJP(torch.autograd.Function):
    forward = staticmethod(_scope['_shared_forward'])
    backward = staticmethod(_scope['_shared_backward'])


def native_marlin_shared_host_dense_vjp(inputs, dense_cpu_weight, spec, prepared_provider):
    return SharedHostDenseNativeMarlinVJP.apply(inputs, dense_cpu_weight, spec, prepared_provider)
