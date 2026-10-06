"""Default CPU-dry mixed per-rank connections; closed32 math/caps unchanged."""
from types import FunctionType
from contextlib import contextmanager
import V8_connections_fixed_six_async_v1 as controls

globals().update({name: value for name, value in vars(controls).items() if not name.startswith('__')})
import V8_connections_fixed_six_async_v1 as controls
require(digest(controls.__file__) == 'eb1b23f7f12a533647176b1bf6fa5ff65412001861c2d1a28d7d68b432a219d5',
        'Exact cold-controls wrapper source required')
IDENT = 'V8MIXEDCONNECTIONSSIXASYNCV1'
UNIT = 'grpo-lab-v8mixedconnectionssixasyncv1.service'
PORT = 29858
ARM = 'mixed'
CONNECTIONS_BY_RANK = (8, 8, 32, 32, 32, 8)
CONTRACT = {**controls.unchanged.CONTRACT, 'change': 'mixed_compute_connections_only',
    'compute_connections_by_physical_rank': list(CONNECTIONS_BY_RANK),
    'coordinator_compute_connections': 8, 'CUDA_DEVICE_MAX_COPY_CONNECTIONS': 8}
RESOURCE = {**controls.unchanged.RESOURCE, 'ports': [PORT]}


def bind(function):
    value = FunctionType(function.__code__, globals(), function.__name__, function.__defaults__, function.__closure__)
    value.__kwdefaults__ = function.__kwdefaults__
    return value


for _name, _value in vars(controls).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(controls):
        globals()[_name] = bind(_value)
pending_storage_observer = contextmanager(bind(controls.pending_storage_observer.__wrapped__))
_numeric_gate = bind(controls.unchanged.execution_gate)
child_command = bind(controls.unchanged.child_command)


def expected_environment(rank=None):
    require(rank is None or type(rank) is int and rank in range(6), 'Exact physical rank0..5 required')
    return {'CUDA_DEVICE_MAX_CONNECTIONS': str(8 if rank is None else CONNECTIONS_BY_RANK[rank]),
            'CUDA_DEVICE_MAX_COPY_CONNECTIONS': '8'}


def before_torch():
    require('torch' not in sys.modules, 'Mixed connection attestation required before Torch')
    rank_text = os.environ.get('RANK')
    rank = None if rank_text is None else int(rank_text)
    if rank is None:
        require(os.environ.get('LOCAL_RANK') is None and os.environ.get('WORLD_SIZE') is None,
                'Fresh coordinator must not inherit a worker rank')
    else:
        require(rank_text == str(rank) and os.environ.get('LOCAL_RANK') == str(rank)
                and os.environ.get('WORLD_SIZE') == '6', 'Exact one-host physical rank mapping required before Torch')
    actual = {name: os.environ.get(name) for name in expected_environment(rank)}
    require(actual == expected_environment(rank), 'Actual per-rank compute map and fixed COPY8 required before Torch')
    return actual


def execution_gate(output, owner_path, manifest_path, rank=None):
    require('torch' not in sys.modules and {name: os.environ.get(name) for name in expected_environment()} == expected_environment(),
            'Every fresh entry must inherit explicit coordinator compute8/COPY8 before admission')
    if rank is None:
        require(all(os.environ.get(name) is None for name in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE')),
                'Fresh coordinator rank environment required')
    else:
        require(type(rank) is int and rank in range(6) and os.environ.get('RANK') == str(rank)
                and os.environ.get('LOCAL_RANK') == str(rank) and os.environ.get('WORLD_SIZE') == '6',
                'Exact fixed six-rank mapping required before any connection mutation')
    # Original gate binds exact manifest/UUID roster, source, admission, owner,
    # cgroup and CUDA-visible physical rank while Torch is still absent.
    manifest, owner = _numeric_gate(output, owner_path, manifest_path, rank)
    require('torch' not in sys.modules, 'Admission must remain pre-Torch')
    if rank is not None:
        os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = str(CONNECTIONS_BY_RANK[rank])
    before_torch()
    return manifest, owner


def worker_tree():
    tree = controls.worker_tree()
    kinds = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == 'V8_connections_fixed_six_async_rank_result_v1':
            node.value = 'V8_mixed_connections_fixed_six_async_rank_result_v1'; kinds += 1
    require(kinds == 1, 'Only truthful mixed rank-result kind may change')
    return ast.fix_missing_locations(tree)


def main_tree():
    tree = controls.main_tree()
    checks = kinds = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'require' \
                and len(node.args) == 2 and isinstance(node.args[1], ast.Constant) \
                and node.args[1].value == 'Every fresh child must attest identical declared connection environment':
            node.args[0] = ast.parse("all(row['physical_index'] == rank and row['CUDA_connection_environment_before_Torch'] == expected_environment(rank) and row['connection_arm'] == ARM for rank, row in enumerate(rows))", mode='eval').body
            node.args[1].value = 'Every admitted physical rank must attest its exact mixed compute/COPY map'; checks += 1
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for suffix in ('CPU_plan', 'component_result'):
                if node.value == 'V8_connections_fixed_six_async_' + suffix + '_v1':
                    node.value = 'V8_mixed_connections_fixed_six_async_' + suffix + '_v1'; kinds += 1
    require((checks, kinds) == (1, 2), 'Only mixed coordinator/rank mapping predicate and truthful kinds may change')
    return ast.fix_missing_locations(tree)


_scope = dict(globals())
exec(compile(worker_tree(), __file__, 'exec'), _scope)
worker = bind(_scope['worker'])
exec(compile(main_tree(), __file__, 'exec'), _scope)
main = bind(_scope['main'])


if __name__ == '__main__':
    main()
