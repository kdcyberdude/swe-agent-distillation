"""ROOT-only additive local profile namespace repair; default CPU dry."""
import launch_V8_global8767_profile_parent_v2 as source_local_parent
import V8_local8767_profile_component_v2 as local_probe

globals().update({name: value for name, value in vars(source_local_parent).items() if not name.startswith('__')})
probe = local_probe
OUT, CONFIG = probe.OUT, probe.CONFIG
PACKET = LAB / 'reports/V8_local8767_profile_v2_CPU_candidate.json'
REUSED_PROFILE_PACKET = LAB / 'reports/V8_local8767_profile_v1_CPU_candidate.json'
REUSED_PROFILE_CHECK = LAB / 'reports/V8_local8767_profile_v1_ROOT_source_check.json'
for _name, _value in tuple(vars(source_local_parent).items()):
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(source_local_parent):
        globals()[_name] = FunctionType(_value.__code__, globals(), _value.__name__,
                                       _value.__defaults__, _value.__closure__)
live_preflight = source_local_parent.probe.retained(source_local_parent.live_preflight, {'O': OUT})
build = FunctionType(source_local_parent.build.__code__.replace(co_consts=tuple(
    'V8_local8767_profile_v2_CPU_candidate' if value == 'V8_global8767_profile_v2_CPU_candidate' else value
    for value in source_local_parent.build.__code__.co_consts)), globals(),
    source_local_parent.build.__name__, source_local_parent.build.__defaults__, source_local_parent.build.__closure__)
root_source_check = FunctionType(source_local_parent.root_source_check.__code__.replace(co_consts=tuple(
    'V8_local8767_profile_v2_ROOT_source_check' if value == 'V8_global8767_profile_v2_ROOT_source_check' else value
    for value in source_local_parent.root_source_check.__code__.co_consts)), globals())

if __name__ == '__main__': main()
