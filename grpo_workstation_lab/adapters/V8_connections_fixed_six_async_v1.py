"""CPU-dry cold-process connection discriminator; closed32 arithmetic unchanged."""
import ast
import inspect
import textwrap
from contextlib import contextmanager
from types import FunctionType
import V8_thirtytwo_stream_fixed_six_async_v1 as unchanged

globals().update({name: value for name, value in vars(unchanged).items() if not name.startswith('__')})
import V8_thirtytwo_stream_fixed_six_async_v1 as unchanged
require(digest(unchanged.__file__) == '3143c44861829d843d742fb10b23f6767d884ada260f845f82e24a42c9c44019',
        'Exact naturally closed32 worker required')
ARMS = {'eight_before': ('V8CONNECTIONSSIXASYNC8BEFOREV1', 8, 29855),
        'thirtytwo': ('V8CONNECTIONSSIXASYNC32V1', 32, 29856),
        'eight_after': ('V8CONNECTIONSSIXASYNC8AFTERV1', 8, 29857)}
IDENT = 'V8CONNECTIONSSIXASYNCV1'
UNIT = 'grpo-lab-v8connectionssixasyncv1.service'
ARM, EXPECTED_CONNECTIONS = None, None
CONTRACT = {**unchanged.CONTRACT, 'change': 'cold_process_connections_only',
            'declared_expected_connections': None, 'CUDA_DEVICE_MAX_COPY_CONNECTIONS': 8}
PORT = 29855
RESOURCE = {**unchanged.RESOURCE, 'ports': [PORT]}


def bind(function):
    result = FunctionType(function.__code__, globals(), function.__name__, function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


for _name, _value in vars(unchanged).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(unchanged):
        globals()[_name] = bind(_value)
pending_storage_observer = contextmanager(bind(unchanged.pending_storage_observer.__wrapped__))


def configure(arm, expected_connections):
    """ROOT CPU constructor and every fresh entry select one of three fixed jobs."""
    global ARM, EXPECTED_CONNECTIONS, IDENT, UNIT, PORT, CONTRACT, RESOURCE
    require('torch' not in sys.modules and arm in ARMS and type(expected_connections) is int
            and expected_connections == ARMS[arm][1], 'Explicit fixed arm and matching8/32 declaration required BEFORE Torch')
    ARM, EXPECTED_CONNECTIONS = arm, expected_connections
    IDENT = ARMS[arm][0]
    UNIT = 'grpo-lab-' + IDENT.lower() + '.service'
    PORT = ARMS[arm][2]
    RESOURCE = {**unchanged.RESOURCE, 'ports': [PORT]}
    CONTRACT = {**unchanged.CONTRACT, 'change': 'cold_process_connections_only',
        'connection_arm': arm, 'declared_expected_connections': expected_connections,
        'CUDA_DEVICE_MAX_COPY_CONNECTIONS': 8}
    return {'arm': ARM, 'expected_connections': EXPECTED_CONNECTIONS, 'id': IDENT, 'unit': UNIT, 'port': PORT}


def before_torch():
    require('torch' not in sys.modules and ARM in ARMS and EXPECTED_CONNECTIONS == ARMS[ARM][1],
            'One explicit cold-process arm required before Torch')
    expected = {'CUDA_DEVICE_MAX_CONNECTIONS': str(EXPECTED_CONNECTIONS), 'CUDA_DEVICE_MAX_COPY_CONNECTIONS': '8'}
    actual = {name: os.environ.get(name) for name in expected}
    require(actual == expected, 'Explicit declared compute connections and fixed COPYconnections8 required BEFORE Torch')
    return actual


_unchanged_gate = bind(unchanged.execution_gate)
_unchanged_child_command = bind(unchanged.child_command)


def execution_gate(output, owner_path, manifest_path, rank=None):
    before_torch()
    return _unchanged_gate(output, owner_path, manifest_path, rank)


def child_command(output, owner, manifest):
    require(ARM in ARMS and EXPECTED_CONNECTIONS == ARMS[ARM][1], 'Declared job required before child construction')
    return [*_unchanged_child_command(output, owner, manifest), '--arm', ARM,
            '--expected-connections', str(EXPECTED_CONNECTIONS)]


def worker_tree():
    tree = unchanged.worker_tree()
    imports = identities = kinds = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == 'worker':
            for index, statement in enumerate(node.body):
                if isinstance(statement, ast.Import) and [item.name for item in statement.names] == ['torch']:
                    node.body[index:index] = ast.parse('connection_environment = before_torch()').body
                    imports += 1
                    break
        elif isinstance(node, ast.Dict) and any(isinstance(key, ast.Constant) and key.value == 'GPU_uuid' for key in node.keys):
            node.keys.extend([ast.Constant('CUDA_connection_environment_before_Torch'), ast.Constant('connection_arm')])
            node.values.extend([ast.Name('connection_environment', ast.Load()), ast.Name('ARM', ast.Load())])
            identities += 1
        elif isinstance(node, ast.Constant) and node.value == 'V8_thirtytwo_stream_fixed_six_async_rank_result_v1':
            node.value = 'V8_connections_fixed_six_async_rank_result_v1'; kinds += 1
    require((imports, identities, kinds) == (1, 1, 1), 'Only pre-import connection attestation/result metadata may change')
    return ast.fix_missing_locations(tree)


def main_tree():
    tree = ast.parse(textwrap.dedent(inspect.getsource(unchanged.main)))
    gates = rows = metadata = kinds = 0
    class ConnectionsOnly(ast.NodeTransformer):
        def visit_Assign(self, node):
            nonlocal gates, rows
            self.generic_visit(node)
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == 'execution_gate':
                gates += 1
                return [node, *ast.parse('connection_environment = before_torch()').body]
            if any(isinstance(target, ast.Name) and target.id == 'rows' for target in node.targets):
                rows += 1
                return [node, *ast.parse("require(all(row['CUDA_connection_environment_before_Torch'] == connection_environment and row['connection_arm'] == ARM for row in rows), 'Every fresh child must attest identical declared connection environment')").body]
            return node
        def visit_Dict(self, node):
            nonlocal metadata
            self.generic_visit(node)
            keys = [key.value for key in node.keys if isinstance(key, ast.Constant)]
            if 'owner' in keys and 'started' in keys or 'rank_result_paths' in keys:
                node.keys.extend([ast.Constant('CUDA_connection_environment_before_Torch'), ast.Constant('connection_arm')])
                node.values.extend([ast.Name('connection_environment', ast.Load()), ast.Name('ARM', ast.Load())])
                metadata += 1
            return node
        def visit_Constant(self, node):
            nonlocal kinds
            names = {'V8_eight_stream_fixed_six_CPU_plan_v1': 'V8_connections_fixed_six_async_CPU_plan_v1',
                     'V8_eight_stream_fixed_six_component_result_v1': 'V8_connections_fixed_six_async_component_result_v1'}
            if isinstance(node.value, str) and node.value in names:
                node.value = names[node.value]; kinds += 1
            return node
    tree = ConnectionsOnly().visit(tree)
    require((gates, rows, metadata, kinds) == (1, 1, 2, 2), 'Only coordinator connection attestation/verification and kind bindings may change')
    return ast.fix_missing_locations(tree)


_scope = dict(globals())
exec(compile(worker_tree(), __file__, 'exec'), _scope)
worker = bind(_scope['worker'])
exec(compile(main_tree(), __file__, 'exec'), _scope)
_coordinator_main = bind(_scope['main'])


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--arm', choices=tuple(ARMS))
    parser.add_argument('--expected-connections', type=int, choices=(8, 32))
    args, remainder = parser.parse_known_args(argv)
    if '--execute' in remainder:
        configure(args.arm, args.expected_connections)
        before_torch()  # Coordinator and worker both reject missing/conflicting env before any Torch import.
    elif args.arm is not None or args.expected_connections is not None:
        configure(args.arm, args.expected_connections)
    result = _coordinator_main(remainder)
    if '--execute' not in remainder:
        result['fixed_cold_process_jobs'] = {name: {'id': values[0], 'expected_connections': values[1], 'port': values[2]}
                                           for name, values in ARMS.items()}
    return result


if __name__ == '__main__':
    main()
