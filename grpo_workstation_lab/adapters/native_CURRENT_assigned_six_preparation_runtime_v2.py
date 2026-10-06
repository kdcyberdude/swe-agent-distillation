"""ID2 startup namespace; frozen V1 numerical/provider code unchanged."""
from types import FunctionType, SimpleNamespace
import native_CURRENT_assigned_six_preparation_runtime_v1 as __prior_namespace

globals().update({name: value for name, value in vars(__prior_namespace).items() if not name.startswith('__')})
for _private in ('__previous', '__core', '__configuration', '__creator'):
    globals()[_private] = vars(__prior_namespace)[_private]
IDENT = 'RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP2'
SUPPORT_MODULE = 'native_CURRENT_assigned_six_preparation_parent_support_v3'
ASSIGNED_PACKET = LAB / 'reports/native_CURRENT_assigned_six_preparation_parent_v2_CPU_preparation.json'
for _name, _value in vars(__prior_namespace).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(__prior_namespace):
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = _bound
gate = SimpleNamespace(**{**vars(__prior_namespace.gate), 'source_gate': assigned_source_gate})
_methods = {}
for _name, _value in vars(__prior_namespace.CurrentRuntime).items():
    if _name in ('__dict__', '__weakref__'): continue
    if isinstance(_value, FunctionType):
        _value = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _value.__kwdefaults__ = vars(__prior_namespace.CurrentRuntime)[_name].__kwdefaults__
    _methods[_name] = _value
CurrentRuntime = type('CurrentRuntime', (), _methods)
