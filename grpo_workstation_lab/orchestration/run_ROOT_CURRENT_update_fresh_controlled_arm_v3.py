"""Reuse the verified phase controller for the fresh FAST2 candidate namespace."""
from types import FunctionType
import run_ROOT_CURRENT_update_fresh_controlled_arm_v2 as _controller_source_v3

globals().update({name: value for name, value in vars(_controller_source_v3).items() if not name.startswith('__')})
for _name, _value in vars(_controller_source_v3).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(_controller_source_v3):
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = _bound

IDS = {**IDS, 'candidate': ('RESUMNATIVEK6UPDATECURRENTFAST2', 'RESUMNATIVEK6RESTOREV6CURRENTFAST2')}

if __name__ == '__main__': main()
