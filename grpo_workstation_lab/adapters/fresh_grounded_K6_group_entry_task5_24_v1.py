"""Fresh canonical #5 fallback: same baseline 24-call cap, earlier compaction."""
import ast
import copy
from types import FunctionType

import fresh_grounded_K6_group_entry_v2 as _task5_entry_source_v1

for name, value in _task5_entry_source_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _task5_entry_source_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _task5_entry_source_v1.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

_tree = copy.deepcopy(_task5_entry_source_v1._prepare_defaults_v2._tree)
_caps = _thresholds = 0
for node in ast.walk(_tree):
    if isinstance(node, ast.Dict):
        for index, key in enumerate(node.keys):
            if isinstance(key, ast.Constant) and key.value == 'max_steps' and isinstance(node.values[index], ast.Constant):
                if node.values[index].value != 60:
                    raise ValueError('Original max-step control changed')
                node.values[index] = ast.Constant(24); _caps += 1
    if isinstance(node, ast.Constant) and node.value == 24576:
        node.value = 8192; _thresholds += 1
if (_caps, _thresholds) != (1, 1):
    raise ValueError('Exact 24-call/8192 controls required')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())


if __name__ == '__main__':
    main()
