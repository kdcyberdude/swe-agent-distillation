"""Prespecified fresh K6 with early compaction and independent current head capture."""
from types import FunctionType

import fresh_grounded_K6_group_entry_v1 as _head_collector_source_v2
import fresh_grounded_K6_capture_CPU_recovery_v1 as _prepare_defaults_v2

for name, value in _head_collector_source_v2.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _head_collector_source_v2.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _head_collector_source_v2.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

_validate_code = _prepare_defaults_v2.validate_episode.__code__
if _validate_code.co_consts.count(24576) != 1:
    raise ValueError('Pinned episode compaction threshold shape changed')
validate_episode = FunctionType(_validate_code.replace(co_consts=tuple(
    8192 if value == 24576 else value for value in _validate_code.co_consts)), globals())


if __name__ == '__main__':
    main()
