"""ID2 entry; original whole-long dispatch and V1 numerical path unchanged."""
from types import FunctionType
import native_CURRENT_assigned_six_preparation_update_v1 as __prior_namespace

globals().update({name: value for name, value in vars(__prior_namespace).items() if not name.startswith('__')})
IDENT = 'RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP2'
for _name, _value in vars(__prior_namespace).items():
    if not isinstance(_value, FunctionType) or _value.__globals__ is not vars(__prior_namespace): continue
    _names = tuple('native_CURRENT_assigned_six_preparation_runtime_v2' if name ==
        'native_CURRENT_assigned_six_preparation_runtime_v1' else name for name in _value.__code__.co_names)
    _bound = FunctionType(_value.__code__.replace(co_names=_names), globals(),
        _value.__name__, _value.__defaults__, _value.__closure__)
    _bound.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = _bound
_main = FunctionType(original.main.__code__, {**vars(original), 'run': run, '__doc__': __doc__},
    original.main.__name__, original.main.__defaults__, original.main.__closure__)
_main.__kwdefaults__ = original.main.__kwdefaults__

if __name__ == '__main__': main()
