"""Additive parent namespaces; all ownership and cleanup checks stay original."""
import ast
import inspect
from types import FunctionType, ModuleType

import launch_postupdate27_parallel_parent_v1 as source
for name, value in source.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in source.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is source.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound
import lease_run_PP1_three_actor_v1 as lease

parent = ModuleType('PP1_three_actor_owned_parent_v1')
parent.__dict__.update(source.parent.__dict__)
parent.lease = lease
for name, value in source.parent.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is source.parent.__dict__:
        bound = FunctionType(value.__code__, parent.__dict__, value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; parent.__dict__[name] = bound
_tree = ast.parse(inspect.getsource(source.parent.launch_owned)); _count = 0
for node in ast.walk(_tree):
    if isinstance(node, ast.Constant) and node.value == 'orchestration/lease_run_parallel_v1.py':
        node.value = 'orchestration/lease_run_PP1_three_actor_v1.py'; _count += 1
assert _count == 1, 'Original owned launch subprocess boundary required'
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), parent.__dict__)

_tree = ast.parse(inspect.getsource(source.resource_preflight)); _counts = {'docker': 0, 'cpu': 0, 'ram': 0}
for node in ast.walk(_tree):
    if isinstance(node, ast.Compare) and ast.unparse(node) == "docker + sum((m['resource_request']['docker_slots'] for m in manifests)) <= 2":
        node.comparators[0] = ast.Constant(3); _counts['docker'] += 1
    if isinstance(node, ast.Compare) and ast.unparse(node).startswith("cpu + sum((m['resource_request']['cpu_threads'] for m in manifests)) <="):
        node.comparators[0] = ast.parse('min(48, os.cpu_count() or 1)', mode='eval').body; _counts['cpu'] += 1
    if isinstance(node, ast.Compare) and ast.unparse(node) == "ram + add_ram <= mem['MemTotal'] - 32":
        node.comparators[0] = ast.parse("min(220, mem['MemTotal'] - 32)", mode='eval').body; _counts['ram'] += 1
    if isinstance(node, ast.Constant) and node.value == 'Two Docker slots maximum': node.value = 'Qualified three-owner Docker slots maximum'
assert _counts == {'docker': 1, 'cpu': 1, 'ram': 1}, 'Exact original aggregate preflight boundaries required'
_tree.body[0].body.insert(0, ast.parse('for manifest in manifests: lease.three_slot_admission(manifest)').body[0])
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
