"""Fresh namespace only; original factory25/V8 six-rank restore mechanics retained."""
import ast
import copy
from types import FunctionType
import launch_native_CURRENT_shared_MLP_stream_fresh_parent_v2 as __fresh_parent_original

globals().update({name: value for name, value in vars(__fresh_parent_original).items() if not name.startswith('__')})
import native_CURRENT_eight_async_fresh_restore_worker_v1 as worker
import native_CURRENT_eight_async_runtime_v1 as current
import native_CURRENT_eight_async_gate_v1 as eight
WORKER = Path(worker.__file__)
PARENT_PACKET = eight.PACKET
update_manifest_link = None
_REPLACEMENTS = {
    'RESUMNATIVEK6RESTOREV6CURRENTFAST1': eight.RESTORE_IDENT,
    'native_CURRENT_shared_MLP_stream_fresh_v1_CPU_candidate': 'native_CURRENT_eight_async_v1_CPU_candidate',
    'native_CURRENT_shared_MLP_stream_fresh_v1_independent_source_review': 'native_CURRENT_eight_async_v1_independent_source_review'}
for _name, _value in vars(__fresh_parent_original).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(__fresh_parent_original):
        constants = tuple(_REPLACEMENTS.get(value, value) if isinstance(value, str) else value for value in _value.__code__.co_consts)
        constants = tuple(value.replace('import native_CURRENT_shared_MLP_stream_fresh_restore_worker_v2 as restore',
            'import native_CURRENT_eight_async_fresh_restore_worker_v1 as restore') if isinstance(value, str) else value for value in constants)
        result = FunctionType(_value.__code__.replace(co_consts=constants), globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        result.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = result
_eight_fresh_tree = copy.deepcopy(__fresh_parent_original._build_tree)
_eight_review_changes = 0
for _node in ast.walk(_eight_fresh_tree):
    if isinstance(_node, ast.Constant) and isinstance(_node.value, str):
        _node.value = _REPLACEMENTS.get(_node.value, _node.value)
    elif isinstance(_node, ast.Compare) and ast.unparse(_node) == "review['status'] == 'pass'":
        _node.comparators[0] = ast.Constant('pass_CPU_source_scope_only'); _eight_review_changes += 1
c.require(_eight_review_changes == 1, 'Only additive review status schema changes in original fresh build')
exec(compile(ast.fix_missing_locations(_eight_fresh_tree), __file__, 'exec'), globals())
_eight_fresh_build = build


def source_pins():
    pins = dict(c.load(eight.PACKET)['source_sha256'])
    return dict(sorted(pins.items()))


def build(args):
    c.require(args.id == eight.RESTORE_IDENT, 'One candidate original-factory fresh namespace required')
    if args.update is not None:
        update_manifest = current.checked({'path': str(args.update.resolve().parent / 'manifest.json'),
            'sha256': p.sha(args.update.resolve().parent / 'manifest.json')})
        eight.source_gate(update_manifest)
        c.require(update_manifest['id'] == eight.IDENT and update_manifest['controlled_arm'] == 'candidate',
            'Exact earned eight/async candidate export required')
        c.require(args.restore_review == update_manifest['eight_async_execution']['independent_review'],
            'Same reviewed execution packet required for ORIGINAL fresh restore')
    return _eight_fresh_build(args)


if __name__ == '__main__': main()
