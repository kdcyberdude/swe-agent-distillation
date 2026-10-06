"""HELD thin shared BASE worker adding only reviewed lazy MLP storage seams."""
import copy
import BASE_shared_host_MLP_cycle_common_v1 as _new_common
import BASE_shared_host_cycle_worker_v2 as _old
import qat_bf16_recomputed_policy_v25_shared_host_mlp_cache_v1 as mlp_caller

globals().update({name: value for name, value in vars(_old).items() if not name.startswith('__')})
common = _new_common
for _name, _value in tuple(vars(_old).items()):
    if _name in vars(_old.common) and _value is vars(_old.common)[_name]:
        globals()[_name] = vars(common)[_name]
    elif isinstance(_value, FunctionType) and _value.__globals__ is vars(_old):
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound
_SCOPE = None
_original_shared_backward = _old.shared_backward


def _cached_branch(*args, **kwargs):
    storage, observer = _SCOPE['MLP'], _SCOPE['observer']
    with mlp_caller.backward_scope(storage, observer):
        result = _original_shared_backward.run_branch(*args, **kwargs)
    profile = storage.cache.readout()
    mlp_caller.clear_before_step(storage)
    return {**result, 'branch': ARM, 'MLP_dense_cache_profile': profile,
        'runtime_storage_exception': 'One sealed shared CPU backing plus lazy one-current-layer MLP fullBF16 GPU operands; unchanged fullBF16 matmul.',
        'MLP_dense_cache_empty_before_step': True, 'MLP_norm_alias_restored_before_step': True}


shared_backward = SimpleNamespace(**{**vars(_original_shared_backward), 'run_branch': _cached_branch})
_factory_tree = ast.parse(inspect.getsource(_old.shared_factory_scope.__wrapped__))
_factory_changes = {'setup': 0, 'scope': 0, 'finally': 0}
for _node in ast.walk(_factory_tree):
    if isinstance(_node, ast.Assign) and ast.unparse(_node.targets[0]) == 'factory':
        require(ast.unparse(_node.value) == 'setup_shared_host_backing(provider.dense, observer, provider)',
            'Original shared factory setup boundary required')
        _node.value = ast.parse("mlp_caller.setup_shared_host_mlp_cache(provider.dense, observer, provider, common._READY[key][0]['sha256'])", mode='eval').body
        _factory_changes['setup'] += 1
    elif isinstance(_node, ast.Assign) and ast.unparse(_node.targets[0]) == '_SCOPE' and isinstance(_node.value, ast.Dict):
        require([key.value for key in _node.value.keys] == ['provider', 'observer', 'factory', 'ready'],
            'Original one-scope dictionary required')
        for _index, _key in enumerate(_node.value.keys):
            if _key.value == 'factory':
                _node.value.values[_index] = ast.Attribute(value=ast.Name(id='factory', ctx=ast.Load()), attr='factory', ctx=ast.Load())
        _node.value.keys.append(ast.Constant('MLP')); _node.value.values.append(ast.Name(id='factory', ctx=ast.Load()))
        _factory_changes['scope'] += 1
    elif isinstance(_node, ast.With) and len(_node.items) == 1 and ast.unparse(_node.items[0].context_expr) == 'original.benchmark.factory25_scope()':
        _node.items.append(ast.withitem(context_expr=ast.parse('mlp_caller.factory_scope(factory)', mode='eval').body))
        _factory_changes['finally'] += 1
require(_factory_changes == {'setup': 1, 'scope': 1, 'finally': 1}, 'Only three exact MLP storage factory boundaries may change')
exec(compile(ast.fix_missing_locations(_factory_tree), __file__, 'exec'), globals())
_scope_generator = shared_factory_scope.__wrapped__

_update_tree = copy.deepcopy(_old._run_trees['_update'])
_step_changes = 0
for _node in ast.walk(_update_tree):
    if hasattr(_node, 'body') and isinstance(_node.body, list):
        for _index, _statement in tuple(enumerate(_node.body)):
            if isinstance(_statement, ast.Assign) and ast.unparse(_statement) == "scale = clip_and_step(policy, optimizer, result['grad_norm'])":
                _node.body.insert(_index, ast.parse("mlp_caller.clear_before_step(_SCOPE['MLP'])").body[0])
                _step_changes += 1
require(_step_changes == 1, 'Only one explicit guard before original soleStep may be inserted')
exec(compile(ast.fix_missing_locations(_update_tree), __file__, 'exec'), globals())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--phase', choices=('update', 'restore'), required=True)
    args = parser.parse_args(); run(args.manifest, args.phase)
