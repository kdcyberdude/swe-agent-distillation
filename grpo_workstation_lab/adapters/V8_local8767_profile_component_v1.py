"""Held local D256/window1024 binding of the original attention profiling probe."""
import copy
import V8_global8767_profile_component_v1 as old

globals().update({name: value for name, value in vars(old).items() if not name.startswith('__')})
IDENT = 'V8LOCAL8767PROFILE5090V1'
UNIT = 'grpo-lab-v8local8767profile5090v1.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/V8_local8767_profile_component_v1.json'
CASE = {'rank': 0, 'layer_type': 'sliding_attention', 'length': 8767,
    'query_heads': 32, 'kv_heads': 16, 'dimension': 256, 'window': 1024}
PROFILE_RANGE = 'V8_original_local8767_FW_BWD_UNTIMED'
CONTRACT = {**old.CONTRACT, 'cases': [CASE],
    'profile_scope': 'Original one-GPU local D256/window1024 component only; no NCCL/full-cycle attribution'}
SHAPES = {'forward': (1, 8767, 32, 256), 'dQ': (1, 32, 8767, 256),
    'dK': (1, 16, 8767, 256), 'dV': (1, 16, 8767, 256)}
for _name, _value in tuple(vars(old).items()):
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(old):
        globals()[_name] = FunctionType(_value.__code__, globals(), _value.__name__,
            _value.__defaults__, _value.__closure__)


def derived_tree(name):
    tree = copy.deepcopy(old.derived_tree(name))
    changes = {'port': 0, 'argv': 0, 'geometry': 0, 'shapes': 0, 'flushes': 0}
    for node in ast.walk(tree):
        text = ast.unparse(node)
        if name == 'preflight':
            if isinstance(node, ast.Constant) and node.value == 29818:
                node.value = 29822; changes['port'] += 1
            elif isinstance(node, ast.Constant) and node.value == '--master-port=29818':
                node.value = '--master-port=29822'; changes['argv'] += 1
            elif isinstance(node, ast.Call) and text.startswith('shared.require((geometry['):
                replacement = ast.parse("shared.require((geometry['num_attention_heads'], "
                    "geometry['num_key_value_heads'], geometry['head_dim'], geometry['sliding_window']) "
                    "== (32, 16, 256, 1024) and geometry['layer_types'].count('sliding_attention') == 50 "
                    "and geometry['layer_types'].count('full_attention') == 10, "
                    "'Original local dimensions/window and50local10global layers required')").body[0].value
                node.args = replacement.args; changes['geometry'] += 1
        elif name == 'run_component':
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'shapes':
                node.value = ast.Name('SHAPES', ast.Load()); changes['shapes'] += 1
            elif isinstance(node, ast.Compare) and text == "readout['kv_flushes'] == 8":
                node.comparators[0].value = 16; changes['flushes'] += 1
    expected = {'port': 1, 'argv': 1, 'geometry': 1, 'shapes': 0, 'flushes': 0} if name == 'preflight' else {
        'port': 0, 'argv': 0, 'geometry': 0, 'shapes': 1, 'flushes': 1}
    shared.require(changes == expected, 'Exact local binding boundaries changed')
    return ast.fix_missing_locations(tree)


preflight, run_component = _bound('preflight'), _bound('run_component')


def replay_tree():
    tree = ast.parse(inspect.getsource(old.profile_baseline_replay))
    kinds = metadata = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == 'original_V8_8767_untimed_operator_summary_v1':
            node.value = 'original_V8_local_8767_untimed_operator_summary_v1'; kinds += 1
        elif isinstance(node, ast.Dict):
            for index, key in enumerate(node.keys):
                if isinstance(key, ast.Constant) and key.value == 'source_bound_shape_metadata':
                    node.values[index] = ast.parse("{'case': CASE, 'query_chunk': 1024, "
                        "'last_query_chunk': 575, 'head_chunk': 4, 'dtype': 'bfloat16', "
                        "**{label: list(shape) for label, shape in SHAPES.items()}}").body[0].value
                    metadata += 1
    shared.require((kinds, metadata) == (1, 1), 'Exact local profile metadata boundary changed')
    return ast.fix_missing_locations(tree)


_namespace = dict(globals())
exec(compile(replay_tree(), __file__, 'exec'), _namespace)
profile_baseline_replay = FunctionType(_namespace['profile_baseline_replay'].__code__, globals())
run = FunctionType(control.run.__code__, {**control.__dict__, '_run': run_component})

if __name__ == '__main__': main()
