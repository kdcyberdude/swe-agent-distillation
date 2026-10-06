"""Same qualification; ROOT parent command prefix uses the working system stdlib."""
from types import FunctionType
import root_qualify_actual_PP1_pool_v2 as _source_v3

for _name, _value in _source_v3.__dict__.items():
    if not _name.startswith('__'):
        globals()[_name] = _value
for _name, _value in _source_v3.__dict__.items():
    if isinstance(_value, FunctionType) and _value.__globals__ is _source_v3.__dict__:
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound

_restart_code_v3 = restart_commands.__code__
assert _restart_code_v3.co_consts.count('benchmarks/.venv/bin/python') == 1
restart_commands = FunctionType(_restart_code_v3.replace(co_consts=tuple(
    '/usr/bin/python3' if value == 'benchmarks/.venv/bin/python' else value
    for value in _restart_code_v3.co_consts)), globals(), restart_commands.__name__,
    restart_commands.__defaults__, restart_commands.__closure__)


if __name__ == '__main__':
    main()
