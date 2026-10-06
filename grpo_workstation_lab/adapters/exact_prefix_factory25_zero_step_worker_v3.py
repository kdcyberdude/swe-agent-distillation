"""Preserved V2 no-step worker, using the actual campaign-counter API."""
from types import FunctionType

import exact_prefix_factory25_zero_step_worker_v2 as _prefix_worker_source_v3

for name, value in _prefix_worker_source_v3.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _prefix_worker_source_v3.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _prefix_worker_source_v3.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

import exact_prefix_factory25_zero_step_benchmark_v3 as benchmark

_mode_v3 = 'same_checkpoint1_fresh_next_group_zero_step'
_changes_v3 = sum(value == 'same_checkpoint1_fresh_group2_zero_step'
    for value in _preflight_v1.__code__.co_consts if isinstance(value, str))
if _changes_v3 != 1:
    raise ValueError('Pinned benchmark admission mode changed')
_preflight_v1 = FunctionType(_preflight_v1.__code__.replace(co_consts=tuple(
    _mode_v3 if value == 'same_checkpoint1_fresh_group2_zero_step' else value
    for value in _preflight_v1.__code__.co_consts)), globals())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
