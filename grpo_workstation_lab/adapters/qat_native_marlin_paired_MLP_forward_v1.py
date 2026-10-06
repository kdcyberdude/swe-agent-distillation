"""DISABLED, unwired one-call gate/up FW with two original cached BF16 VJPs.

The caller owns backing/cache/norm release. Full native output is never retained
across this call. No factory, observer, registry or attention source is changed.
"""
import ast
import copy
import hashlib
from pathlib import Path

import torch
import qat_native_marlin_shared_host_mlp_dense_cache_v1 as original

if hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest() != \
        '7199454b885e277d6bb548f4c4123d45c25e537e4b54b90a7a2953a699df4deb':
    raise ValueError('Exact reviewed MLP cache/VJP source required')
shared, require = original.shared, original.require
ENABLED_BY_DEFAULT = False
_FULL_NATIVE_FORWARD = shared.shared_native_forward


def checked_pair(inputs, gate_weight, up_weight, gate_spec, up_spec):
    for weight in (gate_weight, up_weight):
        shared.require_cpu_dense(weight)
    layer = gate_spec['layer']
    stem = 'model.language_model.layers.' + str(layer) + '.mlp.'
    count, width = gate_spec['shape']
    require(type(layer) is int and 0 <= layer < 60 and up_spec['layer'] == layer
        and gate_spec['stem'] == stem + 'gate_proj' and up_spec['stem'] == stem + 'up_proj'
        and count > 0 and width > 0 and tuple(up_spec['shape']) == (count, width)
        and tuple(gate_weight.shape) == tuple(up_weight.shape) == (count, width),
        'One exact original gate/up physical pair required')
    groups = (gate_spec['stem'], up_spec['stem'])
    require(all(tuple(spec['group_stems']) == groups and tuple(spec['group_shape']) == (2 * count, width)
        for spec in (gate_spec, up_spec))
        and tuple(gate_spec['output_slice']) == (0, count)
        and tuple(up_spec['output_slice']) == (count, 2 * count)
        and gate_spec['path'] == up_spec['path']
        and tuple(gate_spec['checkpoint_stat']) == tuple(up_spec['checkpoint_stat']),
        'Original fused group/source and complementary slices required')
    require(inputs.dtype == torch.bfloat16 and inputs.ndim == 3 and inputs.shape[0] == 1
        and 0 < inputs.shape[1] <= 1024 and inputs.shape[2] == width,
        'One original BF16 bounded MLP token chunk required')
    return count


# Keep original frozen CPU-weight checks/save_for_backward; replace only the
# numeric FW call with this call's checked precomputed contiguous output.
_tree = copy.deepcopy(shared._forward_tree)
_tree.body[0].args.args.append(ast.arg(arg='precomputed'))
_tree.body[0].body.insert(0, ast.parse('ctx._mlp_dense_spec = copy.deepcopy(spec)').body[0])
_changes = 0
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Return) and isinstance(_node.value, ast.Call) \
            and isinstance(_node.value.func, ast.Name) and _node.value.func.id == 'shared_native_forward':
        require(ast.unparse(_node.value) == 'shared_native_forward(inputs, spec, prepared_provider)',
            'Original numeric native FW boundary required')
        _node.value = ast.Name(id='precomputed', ctx=ast.Load())
        _changes += 1
require(_changes == 1, 'Only one numeric forward expression may change')
_namespace = {**shared._scope, 'copy': copy}
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _namespace)


def make_paired_gate_up(cache, prepared_provider):
    require(isinstance(cache, original.MLPDenseCache) and callable(prepared_provider),
        'Caller-owned original MLP cache and prepared provider required')
    separate = original.make_mlp_cached_native_vjp(cache)

    class PrecomputedFrozenVJP(torch.autograd.Function):
        forward = staticmethod(_namespace['_shared_forward'])

        @staticmethod
        def backward(ctx, grad_output):
            # Same original cached full BF16 matmul, one separate node per edge.
            return (*separate.backward(ctx, grad_output), None)

    def gate_up(inputs, gate_weight, up_weight, gate_spec, up_spec, *, enabled=ENABLED_BY_DEFAULT):
        require(type(enabled) is bool, 'Explicit Boolean optional backend flag required')
        if not enabled:
            return (separate.apply(inputs, gate_weight, gate_spec, prepared_provider),
                separate.apply(inputs, up_weight, up_spec, prepared_provider))
        count = checked_pair(inputs, gate_weight, up_weight, gate_spec, up_spec)
        full_spec = copy.deepcopy(gate_spec)
        full_spec['output_slice'] = (0, 2 * count)
        with torch.no_grad():
            full = _FULL_NATIVE_FORWARD(inputs, full_spec, prepared_provider)
            require(full.dtype == inputs.dtype and full.device == inputs.device
                and tuple(full.shape) == (*inputs.shape[:-1], 2 * count) and full.is_contiguous(),
                'Original native full-group output shape/dtype/device required')
            # M1 singleton slices can already be contiguous yet alias full.
            # Explicit owned contiguous copies release full backing before GELU.
            gate = full[..., :count].clone(memory_format=torch.contiguous_format)
            up = full[..., count:].clone(memory_format=torch.contiguous_format)
        del full
        return (PrecomputedFrozenVJP.apply(inputs, gate_weight, gate_spec, prepared_provider, gate),
            PrecomputedFrozenVJP.apply(inputs, up_weight, up_spec, prepared_provider, up))

    return gate_up
