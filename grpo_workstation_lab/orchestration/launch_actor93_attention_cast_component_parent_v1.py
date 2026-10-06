"""Rebind unchanged component dispatch controls; root alone executes."""
from types import FunctionType
import launch_actor93_marlin_o_projection_component_parent_v1 as original

for _name, _value in original.__dict__.items():
    if not _name.startswith('__'): globals()[_name] = _value
PACKET = G / 'reports/actor93_attention_cast_component_v1_CPU_candidate.json'
TEMPLATE = G / 'reports/actor93_attention_cast_component_v1_root_template.json'
O = G / 'experiments/ACTOR93ATTENTIONCASTCOMPONENT1'
for _name, _value in original.__dict__.items():
    if isinstance(_value, FunctionType) and _value.__globals__ is original.__dict__:
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound
if __name__ == '__main__': main()
