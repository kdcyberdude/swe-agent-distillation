"""Unwired factory25 with caller-owned shared CPU frozen dense projections.

This changes dense placement and saved-tensor storage, not the original full
BF16 input VJP. Actual bytes, immutable backing, full named gradients, placement
aware sentinels, export/resume and whole-unit capacity still need qualification.
"""
import ast
import copy
import hashlib
import inspect
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace

import torch

import qat_bf16_recomputed_policy_v1 as original
import qat_bf16_recomputed_policy_v25 as factory25
import qat_native_marlin_shared_host_dense_vjp_v1 as shared

ORIGINAL_SHA = '5c7375ef106dbd268d09f46b4dbf19abcb0d7e0fb480af831a63abfd28316a92'
if factory25.init_policy is not original.init_policy or hashlib.sha256(
        Path(original.__file__).read_bytes()).hexdigest() != ORIGINAL_SHA:
    raise ValueError('Exact original factory25 initializer required')

PROFILE = 'unwired_factory25_shared_host410_frozen_full_dense_native_VJP_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def selected_targets(policy):
    selected = {}
    for name, module in policy.named_modules():
        if not hasattr(module, '_actor_native_marlin_spec'):
            continue
        weight, spec = module.weight, module._actor_native_marlin_spec
        require(type(module) is torch.nn.Linear and name.startswith('text_model.layers.')
            and module.bias is None and weight.is_meta and weight.dtype == torch.bfloat16
            and not weight.requires_grad and weight.is_leaf
            and tuple(weight.shape) == tuple(spec['shape'])
            and tuple(weight.stride()) == (weight.shape[1], 1)
            and spec['layer'] == int(name.split('.')[2]), 'Original frozen native meta projection required: ' + name)
        selected[name + '.weight'] = (module, spec)
    require(len(policy.text_model.layers) == 60 and len(selected) == 410
        and len({id(module.weight) for module, _ in selected.values()}) == 410,
        'Exactly410 physical frozen projections in original60 layers required')
    return selected


def ignored_in_layer(layer, selected):
    physical = {id(parameter) for parameter in layer.parameters()}
    return {module.weight for module, _ in selected.values() if id(module.weight) in physical}


def load_shared_dense(name, source, target, selected, dense_provider):
    module, spec = selected[name]
    require(source == spec['stem'] + '.weight' and target.is_meta and not target.requires_grad
        and target.untyped_storage()._cdata == module.weight.untyped_storage()._cdata,
        'Exact original selected dense loader key/storage required')
    value = dense_provider(name, spec)
    shared.require_cpu_dense(value)
    require(tuple(value.shape) == tuple(target.shape) == tuple(spec['shape'])
        and tuple(value.stride()) == tuple(target.stride()) == (value.shape[1], 1),
        'Caller shared CPU view must preserve exact original full BF16 shape/stride')
    return value


def require_assigned_views(policy, selected, loaded):
    for name in selected:
        actual, value = policy.get_parameter(name), loaded[name]
        shared.require_cpu_dense(actual)
        require(actual.untyped_storage()._cdata == value.untyped_storage()._cdata
            and actual.storage_offset() == value.storage_offset()
            and tuple(actual.shape) == tuple(value.shape) and tuple(actual.stride()) == tuple(value.stride()),
            'Assigned frozen parameter must retain the caller shared CPU view: ' + name)


_tree = ast.parse(inspect.getsource(original.init_policy))
_original_tree = copy.deepcopy(_tree)
_changes = {'setup': 0, 'layer': 0, 'root': 0, 'value': 0, 'placement': 0, 'lifetime': 0}


class SharedInitializer(ast.NodeTransformer):
    def visit_Assign(self, node):
        text = ast.unparse(node)
        if text == 'tied = policy.text_model.embed_tokens.weight':
            _changes['setup'] += 1
            return [node, *ast.parse('selected = selected_targets(policy)\n'
                'ignored = {module.weight for module, _ in selected.values()}').body]
        if text.startswith('loaded[name] = distribute_tensor('):
            require(isinstance(node.value, ast.IfExp) and ast.unparse(node.value.test) == 'isinstance(target, DTensor)',
                'Original dense/non-dense placement boundary changed')
            node.value = ast.IfExp(test=ast.parse('name in selected', mode='eval').body,
                body=ast.Name(id='value', ctx=ast.Load()), orelse=node.value)
            _changes['placement'] += 1
        return self.generic_visit(node)

    def visit_If(self, node):
        if ast.unparse(node.test) == 'source is None':
            _changes['value'] += 1
            return ast.If(test=ast.parse('name in selected', mode='eval').body,
                body=ast.parse('value = load_shared_dense(name, source, target, selected, dense_provider)').body,
                orelse=[node])
        return self.generic_visit(node)

    def visit_Call(self, node):
        text = ast.unparse(node)
        if text == 'fully_shard(layer, mesh=mesh)':
            node.keywords.append(ast.keyword(arg='ignored_params',
                value=ast.parse('ignored_in_layer(layer, selected)', mode='eval').body))
            _changes['layer'] += 1
        elif text == 'fully_shard(policy, mesh=mesh, ignored_params={tied})':
            node.keywords[-1].value = ast.parse('{tied} | ignored', mode='eval').body
            _changes['root'] += 1
        return self.generic_visit(node)

    def visit_Return(self, node):
        require(ast.unparse(node.value) == '(policy, mesh)', 'Original initializer return boundary changed')
        _changes['lifetime'] += 1
        return [*ast.parse('require_assigned_views(policy, selected, loaded)\n'
            'policy._shared_host_frozen_backing_owner = backing_owner\n'
            'policy._shared_host_frozen_views = tuple(loaded[name] for name in selected)\n'
            'policy._shared_host_frozen_profile = PROFILE').body, node]


_tree = SharedInitializer().visit(_tree)
require(_changes == {'setup': 1, 'layer': 1, 'root': 1, 'value': 1, 'placement': 1, 'lifetime': 1},
    'Only six exact shared-dense initializer boundaries may change')
_tree = ast.fix_missing_locations(_tree)


def setup_shared_host_backing(dense_provider, prepared_provider, backing_owner):
    """Return isolated compatible make/init functions; no factory registry mutation.

    Caller must retain the backing owner and descriptor until all workers and
    saved tensors have gone. This leaf never creates, closes or qualifies it.
    """
    require(callable(dense_provider) and callable(prepared_provider) and backing_owner is not None,
        'Explicit dense/prepared providers and backing lifetime owner required')
    namespace = {**original.init_policy.__globals__, **globals(),
        'dense_provider': dense_provider, 'backing_owner': backing_owner}
    exec(compile(_tree, __file__, 'exec'), namespace)
    initializer = namespace['init_policy']

    def make_policy(base):
        policy = factory25.make_policy(base)
        selected = selected_targets(policy)
        forward = FunctionType(shared.native._native_linear_forward.__code__,
            {**shared.native.__dict__, 'native_marlin_fixed_base': lambda inputs, weight, spec:
                shared.native_marlin_shared_host_dense_vjp(inputs, weight, spec, prepared_provider)},
            argdefs=shared.native._native_linear_forward.__defaults__)
        for module, _ in selected.values():
            module.forward = MethodType(forward, module)
        policy._shared_host_frozen_backing_owner = backing_owner
        return policy

    return SimpleNamespace(make_policy=make_policy, init_policy=initializer,
        bf16_lora_forward=factory25.bf16_lora_forward, profile=PROFILE,
        production_admission=False, actual_byte_gradient_capacity_or_speed_qualified=False)
