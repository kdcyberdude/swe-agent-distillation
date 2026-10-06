"""Original frozen runner bytes/capture; loaded docker_args alone uses6GiB."""
import ast
import copy
import inspect
from types import FunctionType, SimpleNamespace
import fresh_grounded_K6_capture_PP1_three_actor_v1 as _resource_capture_source_v2

for name, value in _resource_capture_source_v2.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _resource_capture_source_v2.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _resource_capture_source_v2.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound


def _bound_docker_args(module):
    tree = ast.parse(inspect.getsource(module.docker_args)); changes = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == '--memory=8g':
            node.value = '--memory=6g'; changes += 1
    common.require(changes == 1, 'Exact frozen Docker memory option required')
    exec(compile(ast.fix_missing_locations(tree), module.__file__, 'exec'), module.__dict__)


_frozen_entry_tree_v2 = ast.parse(inspect.getsource(frozen.run_frozen_entry))
_frozen_entry_changes_v2 = 0
for index, node in enumerate(_frozen_entry_tree_v2.body[0].body):
    if isinstance(node, ast.Expr) and ast.unparse(node) == 'spec.loader.exec_module(module)':
        _frozen_entry_tree_v2.body[0].body.insert(index + 1, ast.parse('_bound_docker_args(module)').body[0])
        _frozen_entry_changes_v2 += 1; break
common.require(_frozen_entry_changes_v2 == 1, 'Exact hash-checked frozen runner load boundary required')
# The function must retain the frozen runner globals and original updated-policy guard.
_resource_frozen_namespace_v2 = {**frozen.__dict__, '_bound_docker_args': _bound_docker_args}
exec(compile(ast.fix_missing_locations(_frozen_entry_tree_v2), __file__, 'exec'), _resource_frozen_namespace_v2)
run_frozen_entry = _resource_frozen_namespace_v2['run_frozen_entry']
_resource_install_capture_v2 = _resource_capture_source_v2.install_capture


def install_capture(binding):
    _resource_install_capture_v2(binding)
    frozen.capture1.runpy = SimpleNamespace(run_path=run_frozen_entry)


_resource_capture_tree_v2 = copy.deepcopy(_resource_capture_source_v2._tree)
_manifest_index_v2 = next(index for index, node in enumerate(_resource_capture_tree_v2.body[0].body)
    if isinstance(node, ast.Assign) and ast.unparse(node) == 'manifest = common.load(path)')
_resource_capture_tree_v2.body[0].body.insert(_manifest_index_v2 + 1, ast.parse("""
common.require(manifest['kind'] == 'fresh_grounded_PP1_three_actor_K6_parent_v2'
    and manifest['resource_request']['host_ram_peak_gib_estimate'] == 22
    and manifest['resource_request']['docker_slots'] == 3
    and manifest['Docker_memory_limit_bytes'] == 6442450944,
    'Explicit reviewed214GiB collector and6GiB Docker bound required')
""").body[0])
exec(compile(ast.fix_missing_locations(_resource_capture_tree_v2), __file__, 'exec'), globals())

if __name__ == '__main__': main()
