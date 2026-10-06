"""ROOT-only local four-stream component binding; default CPU dry."""
import launch_V8_global8767_four_stream_parent_v2 as source_local_stream_parent
import V8_local8767_four_stream_component_v2 as local_stream_probe

globals().update({name: value for name, value in vars(source_local_stream_parent).items() if not name.startswith('__')})
probe = local_stream_probe
OUT, CONFIG = probe.OUT, probe.CONFIG
PACKET = LAB / 'reports/V8_local8767_four_stream_v2_CPU_candidate.json'
REUSED_PROFILE_PACKET = LAB / 'reports/V8_local8767_profile_v2_CPU_candidate.json'
REUSED_PROFILE_CHECK = LAB / 'reports/V8_local8767_profile_v2_ROOT_source_check.json'
for _name, _function in tuple(vars(source_local_stream_parent).items()):
    if isinstance(_function, FunctionType) and _function.__globals__ is vars(source_local_stream_parent):
        globals()[_name] = FunctionType(_function.__code__, globals(), _function.__name__, _function.__defaults__, _function.__closure__)
build = FunctionType(source_local_stream_parent.build.__code__.replace(co_consts=tuple(
    'V8_local8767_four_stream_v2_CPU_candidate' if value == 'V8_global8767_four_stream_v2_CPU_candidate' else value
    for value in source_local_stream_parent.build.__code__.co_consts)), globals(),
    source_local_stream_parent.build.__name__, source_local_stream_parent.build.__defaults__, source_local_stream_parent.build.__closure__)
root_source_check = FunctionType(source_local_stream_parent.root_source_check.__code__.replace(co_consts=tuple(
    'V8_local8767_four_stream_v2_ROOT_source_check' if value == 'V8_global8767_four_stream_v2_ROOT_source_check' else value
    for value in source_local_stream_parent.root_source_check.__code__.co_consts)), globals())
live_preflight = probe.retained(source_local_stream_parent.live_preflight, {'O': OUT})

if __name__ == '__main__': main()
