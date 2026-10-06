"""Conditional root-only BASE #5 fresh K6 matching the working 24-call baseline."""
import ast
import copy
import inspect
from types import FunctionType

import launch_fresh_grounded_K6_parent_v3 as _task5_launcher_source_v1
import launch_fresh_grounded_K6_parent_v1 as _generic_launcher_source_v1

for name, value in _task5_launcher_source_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _task5_launcher_source_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _task5_launcher_source_v1.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

PACKET = LAB / 'reports/fresh_grounded_K6_task5_24_collector_v1_CPU_candidate.json'
ENTRY = LAB / 'adapters/fresh_grounded_K6_group_entry_task5_24_v1.py'
TASK, SEED_BASE = 'fastapi_14301', 2026100480

# Adjust only the canonical task-number guard; retain the actual fixed actor gate.
_constants = _bounded_build_v3.__code__.co_consts
if _constants.count(8) != 1:
    raise ValueError('Exact canonical task-number guard changed')
_bounded_build_v3 = FunctionType(_bounded_build_v3.__code__.replace(co_consts=tuple(
    5 if value == 8 else 'Fixed canonical #5 and six prespecified new seeds required'
    if value == 'Fixed canonical #8 and six prespecified new seeds required' else value
    for value in _constants)), globals())

_tree = ast.parse(inspect.getsource(_generic_launcher_source_v1.build))
_tree.body[0].name = '_original_build_v2'
_caps = 0
for node in ast.walk(_tree):
    if isinstance(node, ast.List):
        for index, item in enumerate(node.elts[:-1]):
            if isinstance(item, ast.Constant) and item.value == '--max-steps':
                if not isinstance(node.elts[index + 1], ast.Constant) or node.elts[index + 1].value != '60':
                    raise ValueError('Original call argv changed')
                node.elts[index + 1] = ast.Constant('24'); _caps += 1
if _caps != 1:
    raise ValueError('Exactly one max-step argv adjustment required')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
_task5_build_v1 = build
_task5_pins_v1 = source_pins


def build(args, binding):
    manifest = _task5_build_v1(args, binding)
    manifest.update(maximum_calls=24, conditional_fallback_if_no_qualified_mixed_current_group=True,
        fallback_reason='Match actual legacy #5/2048-output/24-call baseline; move only compaction to8192.',
        original_current_group_preserved='FRESHHEADK6REQ8ITER3',
        six_new_attempts_no_existing_group_reuse=True, rewards_prespecified_or_targeted=False)
    return manifest


def source_pins():
    pins = _task5_pins_v1()
    for path in (Path(__file__), ENTRY, LAB / 'tests/test_fresh_grounded_K6_task5_24_collector_v1.py'):
        pins[str(path.relative_to(ROOT))] = c.sha(path)
    return dict(sorted(pins.items()))


_cli = copy.deepcopy(_task5_launcher_source_v1._cli)
_defaults = {'--id': 'FRESHHEADK6FASTAPI5QUAL1', '--task': TASK, '--seed-base': SEED_BASE, '--iteration': 1}
_changes = 0
for node in ast.walk(_cli):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
        if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value in _defaults:
            for keyword in node.keywords:
                if keyword.arg == 'default':
                    keyword.value = ast.Constant(_defaults[node.args[0].value]); _changes += 1
    if isinstance(node, ast.Dict):
        for index, key in enumerate(node.keys):
            if isinstance(key, ast.Constant) and key.value == 'max_steps' and isinstance(node.values[index], ast.Constant):
                if node.values[index].value == 60:
                    node.values[index] = ast.Constant(24)
if _changes != len(_defaults):
    raise ValueError('Exact conditional fallback CLI defaults changed')
exec(compile(ast.fix_missing_locations(_cli), __file__, 'exec'), globals())


if __name__ == '__main__':
    main()
