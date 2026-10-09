"""Held source bridge for original BF16 backward ownership; no runtime admission."""
import ast
import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NATIVE = ROOT / 'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py'
NATIVE_SHA = '0c8dd417974f434467fdd6ef72d4b881bc07c7757a3fe17b2854aa47d05506e8'
LOADER = ROOT / 'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v1.py'
LOADER_SHA = '5c7375ef106dbd268d09f46b4dbf19abcb0d7e0fb480af831a63abfd28316a92'
FACTORY25 = ROOT / 'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v25.py'
FACTORY25_SHA = 'a5603beb2902164f07e4fee017b5c2d280a2d0977ce919b54c7dd734ccd294f0'
OWNER = HERE / 'sft31_layer_backward_owner_v1.draft.py'
OWNER_SHA = 'b552a0f4803ac298b06d1c8bcb9506fc1c0b305bdd366c5889298183e1f6908e'
DECLARATION = '_LAYER_BACKWARD_OWNER = None\n'
SETTER = '''def set_native_layer_backward_owner(owner):
    global _LAYER_BACKWARD_OWNER
    require(_LAYER_BACKWARD_OWNER is None and _METRICS['native_forward_calls'] == 0,
        'Backward-only owner must be selected once before native use')
    _LAYER_BACKWARD_OWNER = owner


'''
DISPATCH = '''    if _LAYER_BACKWARD_OWNER is not None:
        return _LAYER_BACKWARD_OWNER.apply(inputs, dense_weight, spec)
'''
ORIGINAL_SHARD = '''    for layer in policy.text_model.layers:
        fully_shard(layer, mesh=mesh)
    fully_shard(policy, mesh=mesh, ignored_params={tied})'''
OWNER_SHARD = '''    ignored = _owner_helper.prepare_ignored_projection_shards(policy, mesh)
    for layer in policy.text_model.layers:
        fully_shard(layer, mesh=mesh, ignored_params=ignored)
    fully_shard(policy, mesh=mesh, ignored_params=ignored | {tied})'''
ORIGINAL_END = '''    old.assert_frozen_base(policy)
    return policy, mesh'''
OWNER_END = '''    old.assert_frozen_base(policy)
    policy._native_layer_backward_owner = _owner_helper.LayerOwner(policy)
    _native_helper.set_native_layer_backward_owner(policy._native_layer_backward_owner)
    return policy, mesh'''


def require(ok, message):
    if not ok:
        raise ValueError(message)


def native_source(source):
    require(hashlib.sha256(source.encode()).hexdigest() == NATIVE_SHA,
            'Exact current native source')
    before = '_CPU_INPUT_LAYOUT_CACHE = {}\n_CPU_INPUT_LAYOUT_LAYER = None\n'
    entry = 'def native_marlin_fixed_base(inputs, dense_weight, spec):\n'
    require(source.count(before) == source.count(entry) == 1, 'Unique native seams')
    changed = source.replace(before, before + DECLARATION, 1)
    changed = changed.replace(entry, SETTER + entry + DISPATCH, 1)
    restored = changed.replace(DECLARATION, '', 1).replace(SETTER, '', 1).replace(DISPATCH, '', 1)
    require(restored == source, 'Exact inverse; original native arithmetic unchanged')
    ast.parse(changed)
    return changed


def initializer_source(source):
    require(source.count(ORIGINAL_SHARD) == source.count(ORIGINAL_END) == 1,
            'Exact original ownership/state seams')
    changed = source.replace(ORIGINAL_SHARD, OWNER_SHARD, 1).replace(ORIGINAL_END, OWNER_END, 1)
    restored = changed.replace(OWNER_SHARD, ORIGINAL_SHARD, 1).replace(OWNER_END, ORIGINAL_END, 1)
    require(restored == source, 'Exact inverse; original load/state/seed/head math unchanged')
    ast.parse(changed)
    return changed


def loader_facade(original, factory25, owner_helper, native_helper):
    """Caller supplies isolated native namespace and original retained owner."""
    require(Path(inspect.getsourcefile(original.init_policy)).resolve() == LOADER
            and hashlib.sha256(LOADER.read_bytes()).hexdigest() == LOADER_SHA
            and factory25.init_policy is original.init_policy
            and Path(factory25.__file__).resolve() == FACTORY25
            and hashlib.sha256(FACTORY25.read_bytes()).hexdigest() == FACTORY25_SHA,
            'Exact current factory loader')
    require(Path(owner_helper.__file__).resolve() == OWNER
            and hashlib.sha256(OWNER.read_bytes()).hexdigest() == OWNER_SHA,
            'Unchanged original BF16 owner')
    require(native_helper.__dict__.get('_LAYER_BACKWARD_OWNER', 'absent') is None
            and native_helper._METRICS['native_forward_calls'] == 0,
            'Fresh isolated owner-aware native namespace')
    namespace = {**original.init_policy.__globals__, '_owner_helper': owner_helper,
                 '_native_helper': native_helper}
    exec(compile(initializer_source(inspect.getsource(original.init_policy)),
                 __file__ + ':ignored_frozen', 'exec'), namespace)
    return SimpleNamespace(make_policy=factory25.make_policy, init_policy=namespace['init_policy'],
                           bf16_lora_forward=factory25.bf16_lora_forward, production_admission=False)
