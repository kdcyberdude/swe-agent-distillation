"""Namespace-only closed pair successor; identical original raw/state/timer gates."""
from types import FunctionType, SimpleNamespace
import root_verify_actual_native_CURRENT_assigned_six_preparation_cycle_v1 as __source

globals().update({name: value for name, value in vars(__source).items()
                  if not name.startswith('__')})
for _private in ('__heterogeneous_reader_source', '__outer_reader_source', '__reader_original'):
    globals()[_private] = vars(__source)[_private]
import native_CURRENT_assigned_six_preparation_runtime_v2 as assigned
import native_CURRENT_assigned_six_preparation_parent_support_v3 as support
for _name, _value in vars(__source).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(__source):
        _constants = tuple('ROOT_actual_native_CURRENT_assigned_six_preparation_cycle_qualification_v2'
            if value == 'ROOT_actual_native_CURRENT_assigned_six_preparation_cycle_qualification_v1'
            else value for value in _value.__code__.co_consts)
        _successor_function = FunctionType(_value.__code__.replace(co_consts=_constants), globals(),
            _value.__name__, _value.__defaults__, _value.__closure__)
        _successor_function.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _successor_function
eight = SimpleNamespace(**{**vars(__source.eight), 'IDENT': assigned.IDENT,
                            'source_gate': assigned.assigned_source_gate})
_candidate_close = LAB / 'orchestration/root_close_native_CURRENT_assigned_six_preparation_cycle_v2.py'
_candidate_fresh = LAB / 'orchestration/root_close_native_CURRENT_assigned_six_preparation_original_fresh_v2.py'

if __name__ == '__main__': main()
