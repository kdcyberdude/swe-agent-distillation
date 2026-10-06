"""Additive saved-clock schema repair; V1 accounting and energy windows stay unchanged."""
from types import FunctionType
import ROOT_CURRENT_assigned_six_preparation_actual_cost_CPU_v1 as _v1

globals().update({name: value for name, value in vars(_v1).items() if not name.startswith('__')})
require(sha(_v1.__file__) == '929dadbbbb792af2ec06f8dbc0ca288c2eee2a3b2f811a21c75f4df1b8fa4d12',
        'Exact preserved V1 cost reader required')
__prior = _v1.__prior

for _name, _value in vars(_v1).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(_v1):
        _bound = FunctionType(_value.__code__, globals(), _value.__name__,
                              _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound

OUTPUT = LAB / 'reports/ROOT_CURRENT_assigned_six_preparation_actual_cost_CPU_v2.json'
MARKDOWN = OUTPUT.with_suffix('.md')


def stamp(row):
    # Workers save UTC/monotonic only. Parent clocks also save time_ns.
    require(type(row['monotonic_ns']) is int, 'Actual saved monotonic phase clock required')
    wall = seconds(row['UTC'])
    if 'time_ns' in row:
        require(type(row['time_ns']) is int and abs(wall - row['time_ns'] / 1e9) <= .001,
                'Actual paired phase clock required when time_ns is saved')
    return row['monotonic_ns'] / 1e9


if __name__ == '__main__': print(json.dumps(main(), sort_keys=True))
