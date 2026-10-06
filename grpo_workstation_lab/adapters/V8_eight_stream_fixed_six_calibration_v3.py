"""V1 diagnostic with the previously working ordinal0/PCI/NVML identity gate."""
import ast
import inspect
from types import FunctionType
import V8_eight_stream_fixed_six_calibration_v1 as original

globals().update({name: value for name, value in vars(original).items() if not name.startswith('__')})
require(digest(original.__file__) == '51e2b08f2bbccb09e93b10aeac3721e0a137f1415ec4d9427576f36ca9b67b6a',
    'Exact failed V1 source must remain unchanged')
IDENT = 'V8EIGHTSTREAMSIX8767V3'
UNIT = 'grpo-lab-v8eightstreamsix8767v3.service'


def verify_physical_rank(rank, props):
    import qat_load_probe as identities
    require(rank in range(6) and identities.EXPECTED_GPUS[rank][1] == UUIDS[rank],
        'Exact original physical identity inventory required')
    expected = (identities.EXPECTED_GPUS[rank],)
    assertion = FunctionType(identities.assert_rank_gpu_identity.__code__,
        {**identities.__dict__, 'EXPECTED_GPUS': expected})
    verifier = FunctionType(identities.verify_rank_gpu.__code__,
        {**identities.__dict__, 'EXPECTED_GPUS': expected, 'assert_rank_gpu_identity': assertion})
    actual = verifier(0)  # Exactly one visible GPU: physical rank is mapped before Torch import.
    require(actual['uuid'] == UUIDS[rank] and props.name == ('NVIDIA GeForce RTX 5090'
        if rank in (0, 1, 5) else 'NVIDIA GeForce RTX 4090'), 'Exact CUDA/NVML identity and GPU name required')
    return {**actual, 'torch_properties_uuid': str(props.uuid)}  # Record format without trusting it.


def worker_tree():
    tree = ast.parse(inspect.getsource(original.worker))
    checks = identities = 0
    class IdentityCheck(ast.NodeTransformer):
        def visit_Expr(self, node):
            nonlocal checks
            if isinstance(node.value, ast.Call) and ast.unparse(node.value).startswith('require(str(props.uuid) == UUIDS[rank]'):
                checks += 1
                return ast.copy_location(ast.parse('actual_identity = verify_physical_rank(rank, props)').body[0], node)
            return self.generic_visit(node)
    tree = IdentityCheck().visit(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for index, key in enumerate(node.keys):
                if isinstance(key, ast.Constant) and key.value == 'GPU_uuid':
                    node.values[index] = ast.parse('actual_identity["uuid"]', mode='eval').body
                    node.keys.extend([ast.Constant('pci_bus_id'), ast.Constant('torch_properties_uuid')])
                    node.values.extend([ast.parse('actual_identity["pci_bus_id"]', mode='eval').body,
                        ast.parse('actual_identity["torch_properties_uuid"]', mode='eval').body])
                    identities += 1
        elif isinstance(node, ast.Constant) and node.value == 'V8_eight_stream_fixed_six_rank_result_v1':
            node.value = 'V8_eight_stream_fixed_six_rank_result_v3'
    require((checks, identities) == (1, 1), 'Exactly one original identity check and one output binding required')
    return ast.fix_missing_locations(tree)


# Preserve the complete numeric, storage, barrier, lifetime and cap code/globals.
for _name in ('memory_snapshot', 'execution_gate', 'child_command', 'wait_for_owner'):
    globals()[_name] = FunctionType(getattr(original, _name).__code__, globals(),
        argdefs=getattr(original, _name).__defaults__)
_scope = dict(globals())
exec(compile(worker_tree(), __file__, 'exec'), _scope)
worker = FunctionType(_scope['worker'].__code__, globals())
_main_code = original.main.__code__.replace(co_consts=tuple({
    'V8_eight_stream_fixed_six_CPU_plan_v1': 'V8_eight_stream_fixed_six_CPU_plan_v3',
    'V8_eight_stream_fixed_six_component_result_v1': 'V8_eight_stream_fixed_six_component_result_v3',
}.get(value, value) if isinstance(value, str) else value for value in original.main.__code__.co_consts))
main = FunctionType(_main_code, globals(), argdefs=original.main.__defaults__)


if __name__ == '__main__':
    main()
