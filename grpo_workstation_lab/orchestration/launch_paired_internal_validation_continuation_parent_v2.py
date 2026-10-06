"""ROOT-only same continuation, budget within actual unchanged owner windows."""
import ast
import copy
import inspect
import math
from types import FunctionType, SimpleNamespace
import launch_paired_internal_validation_continuation_parent_v1 as _continuation_parent_source
import paired_internal_validation_continuation_common_v2 as v
globals().update({name: value for name, value in vars(_continuation_parent_source).items() if not name.startswith('__') and name != 'v'})
PACKET = LAB / 'reports/paired_internal_validation_continuation_v2_CPU_candidate.json'
ENTRY = LAB / 'adapters/paired_internal_validation_continuation_entry_v2.py'
NEW_V2_FILES = ('adapters/paired_internal_validation_continuation_common_v2.py',
    'adapters/paired_internal_validation_continuation_capture_v2.py',
    'adapters/paired_internal_validation_continuation_entry_v2.py',
    'orchestration/launch_paired_internal_validation_continuation_parent_v2.py',
    'orchestration/paired_internal_validation_continuation_budget_v2.json',
    'tests/test_paired_internal_validation_continuation_v2.py')


def owner_window(owner, props, now):
    c.require(props['ActiveState'] == 'active' and int(props['MainPID']) == owner['main_pid']
        and props['InvocationID'] == owner['invocation_id'] and props['ControlGroup'] == owner['control_group'],
        'Original service epoch changed during remaining-window check')
    maximum = first_parent.duration_seconds(props['RuntimeMaxUSec'])
    elapsed = now - int(props['ActiveEnterTimestampMonotonic']) / 1e6
    c.require(0 <= elapsed < maximum <= 12000, 'Original bounded live serving owner required')
    return {'original_owner': owner, 'actual_properties': props, 'actual_runtime_max_seconds': maximum,
        'remaining_seconds': maximum - elapsed, 'runtime_property_changed': False}


runtime_window = FunctionType(first_parent.runtime_window.__code__,
    {**first_parent.__dict__, 'owner_window': owner_window})
_base_bind = FunctionType(first_parent.bind_live.__code__,
    {**first_parent.__dict__, 'v': v, 'runtime_window': runtime_window})
bind_live = FunctionType(_continuation_parent_source.bind_live.__code__,
    {**_continuation_parent_source.bind_live.__globals__, '_original_bind_live_v2': _base_bind})


def cap_budget(manifest):
    windows = manifest['actual_remaining_original_owner_windows']
    c.require(len(windows) == 3, 'Exact BASE/final/frozen three serving windows required')
    remaining = min(row['remaining_seconds'] for row in windows.values())
    timeout = min(manifest['resource_request']['timeout_seconds'], 7500, math.floor(remaining) - 120)
    c.require(timeout >= 120, 'No remaining bounded evaluation window')
    manifest['resource_request']['timeout_seconds'] = timeout
    manifest['actual_continuation_budget'] = {'timeout_seconds': timeout,
        'minimum_remaining_serving_seconds': remaining, 'reserve_seconds': 120,
        'three_worst_case_waves_guaranteed': False, 'serving_lifetime_extension': False}
    return v.manifest_gate(manifest)


def source_pins():
    pins = dict(c.load(_continuation_parent_source.PACKET)['source_sha256'])
    pins[str(_continuation_parent_source.PACKET.relative_to(ROOT))] = c.sha(_continuation_parent_source.PACKET)
    for relative in NEW_V2_FILES:
        path = LAB / relative; pins[str(path.relative_to(ROOT))] = c.sha(path)
    return dict(sorted(pins.items()))


_base_build = FunctionType(_continuation_parent_source.build.__code__,
    {**_continuation_parent_source.build.__globals__, 'v': v, 'ENTRY': ENTRY})
def build(recovery):
    # Original build starts at7500; its final gate now additionally requires V2.
    namespace = {**_base_build.__globals__, 'v': SimpleNamespace(**{
        **vars(v), 'manifest_gate': lambda manifest: manifest})}
    manifest = FunctionType(_base_build.__code__, namespace)(recovery)
    manifest['continuation_dynamic_budget_amendment'] = {'path': str(v.AMENDMENT_CONTINUATION_V2),
        'sha256': c.sha(v.AMENDMENT_CONTINUATION_V2)}
    return v.manifest_gate(manifest)


_tree = ast.parse(inspect.getsource(_continuation_parent_source.main)); _insertions = 0
for node in ast.walk(_tree):
    if hasattr(node, 'body') and isinstance(node.body, list):
        updated = []
        for statement in node.body:
            updated.append(statement)
            if ast.unparse(statement) == 'pins.update(bind_live(manifest))':
                updated.append(ast.parse('cap_budget(manifest)').body[0]); _insertions += 1
            elif isinstance(statement, ast.Assign) and ast.unparse(statement.targets[0]) == "manifest['actual_remaining_original_owner_windows']":
                updated.append(ast.parse('cap_budget(manifest)').body[0]); _insertions += 1
        node.body = updated
assert _insertions == 2
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
if __name__ == '__main__': main()
