"""Conditional full60 dense-shard loader; no packed transport or runtime admission.

The original factory remains unchanged. Call setup only after root admits the
separate packed-owner proof and resource/source packet. Original dense frozen
DTensor shards stay resident; a future packed owner would add storage.
"""
import ast
import copy
import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ORIGINAL = ROOT / 'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v1.py'
FACTORY25 = ROOT / 'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v25.py'
PREPARE = HERE / 'sft31_layer_backward_owner_v1.draft.py'
ORIGINAL_SHA = '5c7375ef106dbd268d09f46b4dbf19abcb0d7e0fb480af831a63abfd28316a92'
FACTORY25_SHA = 'a5603beb2902164f07e4fee017b5c2d280a2d0977ce919b54c7dd734ccd294f0'
PREPARE_SHA = 'b552a0f4803ac298b06d1c8bcb9506fc1c0b305bdd366c5889298183e1f6908e'
PROFILE = 'conditional_full60_original_dense_shards_projection_ignored_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def state_shape_signature(policy):
    return tuple((name, tuple(value.shape), str(value.dtype))
                 for name, value in policy.state_dict().items())


def ignored_in_layer(layer, ignored):
    physical = {id(parameter) for parameter in layer.parameters()}
    return {parameter for parameter in ignored if id(parameter) in physical}


def prepare_exact_targets(policy, mesh, prepare):
    """Guard the unchanged original410 meta-DTensor preparation interface."""
    layers = list(policy.text_model.layers)
    require(len(layers) == 60 and len(policy.config.layer_types) == 60,
            'Original60-layer topology required')
    targets = {}
    for name, module in policy.named_modules():
        if not hasattr(module, '_actor_native_marlin_spec'):
            continue
        spec, weight = module._actor_native_marlin_spec, module.weight
        require(name.startswith('text_model.layers.') and module.bias is None
                and spec['layer'] == int(name.split('.')[2])
                and spec['stem'] == 'model.language_model.' + name.removeprefix('text_model.').removesuffix('.base_layer')
                and tuple(weight.shape) == tuple(spec['shape'])
                and weight.is_meta and not weight.requires_grad
                and str(weight.dtype) == 'torch.bfloat16',
                'Exact original frozen native meta projection required: ' + name)
        targets[name + '.weight'] = module
    require(len(targets) == 410 and len({id(m.weight) for m in targets.values()}) == 410,
            'Exactly410 physical frozen native projections required')
    before = state_shape_signature(policy)
    parameters = {name: id(value) for name, value in policy.named_parameters()}
    tied = policy.text_model.embed_tokens.weight
    require(policy.lm_head.weight is tied, 'Original tied head identity required')
    ignored = prepare(policy, mesh)
    require({id(value) for value in ignored} == {id(m.weight) for m in targets.values()},
            'Preparation must return exactly the new projection Parameter identities')
    require(before == state_shape_signature(policy)
            and policy.text_model.embed_tokens.weight is tied and policy.lm_head.weight is tied,
            'Preparation changed original global state shapes/keys/dtypes or tied head')
    require(all(name in targets or parameters[name] == id(value)
                for name, value in policy.named_parameters()),
            'Preparation changed a norm/head/adapter or other nonprojection parameter')
    for index, layer in enumerate(layers):
        actual = {id(value) for value in ignored_in_layer(layer, ignored)}
        expected = {id(m.weight) for m in targets.values()
                    if m._actor_native_marlin_spec['layer'] == index}
        count = 6 if policy.config.layer_types[index] == 'full_attention' else 7
        require(actual == expected and len(actual) == count,
                'Exact projection ignored set differs for layer ' + str(index))
    return ignored


def initializer_tree(source):
    """Only setup and two exact FSDP ignored_params boundaries may change."""
    tree = ast.parse(source)
    require(len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
            and tree.body[0].name == 'init_policy', 'Original initializer function required')
    changes = {'prepare': 0, 'layer': 0, 'root': 0}

    class ProjectionIgnored(ast.NodeTransformer):
        def visit_Assign(self, node):
            if ast.unparse(node) == 'tied = policy.text_model.embed_tokens.weight':
                changes['prepare'] += 1
                return [node, *ast.parse('_packed_ignored = _packed_owner_prepare(policy, mesh)').body]
            return self.generic_visit(node)

        def visit_Call(self, node):
            text = ast.unparse(node)
            if text == 'fully_shard(layer, mesh=mesh)':
                changes['layer'] += 1
                node.keywords.append(ast.keyword(arg='ignored_params', value=ast.parse(
                    '_packed_owner_layer_ignored(layer, _packed_ignored)', mode='eval').body))
            elif text == 'fully_shard(policy, mesh=mesh, ignored_params={tied})':
                changes['root'] += 1
                node.keywords[-1].value = ast.parse('{tied} | _packed_ignored', mode='eval').body
            return self.generic_visit(node)

    changed = ProjectionIgnored().visit(copy.deepcopy(tree))
    require(changes == {'prepare': 1, 'layer': 1, 'root': 1},
            'Original ignored_params setup boundaries changed')
    return ast.fix_missing_locations(changed)


def setup(original, factory25, prepare):
    """Return isolated factory functions; no registry, model or source mutation."""
    require(factory25.init_policy is original.init_policy
            and Path(factory25.__file__).resolve() == FACTORY25
            and hashlib.sha256(FACTORY25.read_bytes()).hexdigest() == FACTORY25_SHA
            and Path(inspect.getsourcefile(original.init_policy)).resolve() == ORIGINAL
            and hashlib.sha256(ORIGINAL.read_bytes()).hexdigest() == ORIGINAL_SHA
            and Path(inspect.getsourcefile(prepare)).resolve() == PREPARE
            and hashlib.sha256(PREPARE.read_bytes()).hexdigest() == PREPARE_SHA,
            'Pinned original factory25 loader and preparation function required')
    tree = initializer_tree(inspect.getsource(original.init_policy))
    namespace = {**original.init_policy.__globals__,
                 '_packed_owner_prepare': lambda policy, mesh: prepare_exact_targets(policy, mesh, prepare),
                 '_packed_owner_layer_ignored': ignored_in_layer}
    exec(compile(tree, __file__, 'exec'), namespace)
    return SimpleNamespace(make_policy=factory25.make_policy, init_policy=namespace['init_policy'],
                           bf16_lora_forward=factory25.bf16_lora_forward, profile=PROFILE,
                           production_admission=False, packed_transport_installed=False)
