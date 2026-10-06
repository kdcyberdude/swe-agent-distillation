"""ROOT-only local-profile closure; original exact owner/terminal/lease gates."""
import copy
import root_close_actual_V8_global8767_profile_v1 as original
from root_close_actual_V8_global8767_profile_v1 import (
    ast, inspect, math, previous, argparse, json, Path, LAB, ROOT, owned,
    require, load, link, GPU5_UUID, TRACE_CAP, SUMMARY_CAP, ORDER, LABELS,
    bound, end_exact_lease,
)

IDENT = 'V8LOCAL8767PROFILE5090V1'
PACKET_SHA = '47f1c3c01d0afbe13adf5640193b812f17a535ea3e1833db7d3d844fda37b5f6'
ROOT_CHECK_SHA = 'dc6602f9fbb24942371ab4f6f7eca4ac4b4afb84cf48839d248835ca9df837f4'
EXPECTED_OWNER = None
_LITERALS = {
    'reports/V8_global8767_profile_v1_CPU_candidate.json': 'reports/V8_local8767_profile_v1_CPU_candidate.json',
    'configs/V8_global8767_profile_component_v1.json': 'configs/V8_local8767_profile_component_v1.json',
    'reports/V8_global8767_profile_v1_ROOT_source_check.json': 'reports/V8_local8767_profile_v1_ROOT_source_check.json',
    'original_V8_8767_untimed_operator_summary_v1': 'original_V8_local_8767_untimed_operator_summary_v1',
}
_FUNCTION_TREES = {}
for _name in ('immutable_inputs', 'classify', 'completed_links', 'profile_links', 'main'):
    _tree = ast.parse(inspect.getsource(getattr(original, _name)))
    _literal_changes = _flush_changes = 0
    for _node in ast.walk(_tree):
        if isinstance(_node, ast.Constant) and isinstance(_node.value, str) and _node.value in _LITERALS:
            _node.value = _LITERALS[_node.value]; _literal_changes += 1
        elif isinstance(_node, ast.Compare) and ast.unparse(_node) == "readout['kv_flushes'] == 8":
            _node.comparators[0].value = 16; _flush_changes += 1
    require((_literal_changes, _flush_changes) == {
        'immutable_inputs': (3, 0), 'classify': (0, 1), 'completed_links': (1, 0),
        'profile_links': (0, 0), 'main': (0, 0),
    }[_name], 'Exact local closure literal boundary changed')
    _FUNCTION_TREES[_name] = _tree
    exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())

_tree = copy.deepcopy(original._tree)
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Constant) and isinstance(_node.value, str):
        _node.value = _node.value.replace('ROOT_actual_V8_global8767_profile_component_',
            'ROOT_actual_V8_local8767_profile_component_')
_scope = {**previous.__dict__, **globals()}
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)
close = _scope['close']

if __name__ == '__main__': main()
