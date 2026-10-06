"""ROOT-only four-stream component; reuse the original bounded owner controls."""
import ast
import inspect
import launch_V8_global8767_profile_parent_v2 as source_stream_parent
import V8_global8767_four_stream_component_v2 as stream_probe

globals().update({name: value for name, value in vars(source_stream_parent).items() if not name.startswith('__')})
probe = stream_probe
OUT, CONFIG = probe.OUT, probe.CONFIG
PACKET = LAB / 'reports/V8_global8767_four_stream_v2_CPU_candidate.json'
REUSED_PROFILE_PACKET = source_stream_parent.PACKET
REUSED_PROFILE_CHECK = LAB / 'reports/V8_global8767_profile_v2_ROOT_source_check.json'
for _name, _function in tuple(vars(source_stream_parent).items()):
    if isinstance(_function, FunctionType) and _function.__globals__ is vars(source_stream_parent):
        globals()[_name] = FunctionType(_function.__code__, globals(), _function.__name__, _function.__defaults__, _function.__closure__)
build = FunctionType(source_stream_parent.build.__code__.replace(co_consts=tuple(
    'V8_global8767_four_stream_v2_CPU_candidate' if value == 'V8_global8767_profile_v2_CPU_candidate' else value
    for value in source_stream_parent.build.__code__.co_consts)), globals(),
    source_stream_parent.build.__name__, source_stream_parent.build.__defaults__, source_stream_parent.build.__closure__)
root_source_check = FunctionType(source_stream_parent.root_source_check.__code__.replace(co_consts=tuple(
    'V8_global8767_four_stream_v2_ROOT_source_check' if value == 'V8_global8767_profile_v2_ROOT_source_check' else value
    for value in source_stream_parent.root_source_check.__code__.co_consts)), globals())
live_preflight = probe.retained(source_stream_parent.live_preflight, {'O': OUT})
_tree = ast.parse(inspect.getsource(source_stream_parent.main))
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Dict):
        _pairs = [(key, value) for key, value in zip(_node.keys, _node.values)
                  if not isinstance(key, ast.Constant) or key.value not in ('untimed_original_profile_replays', 'tensor_input_shapes_captured')]
        _node.keys, _node.values = [key for key, value in _pairs], [value for key, value in _pairs]
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())

if __name__ == '__main__': main()
