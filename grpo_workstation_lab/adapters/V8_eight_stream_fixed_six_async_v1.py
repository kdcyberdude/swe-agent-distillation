"""Allocator-only successor of the closed V3 synthetic component; default CPU dry."""
import ast
from types import FunctionType
import V8_eight_stream_fixed_six_calibration_v3 as original

globals().update({name: value for name, value in vars(original).items() if not name.startswith('__')})
import V8_eight_stream_fixed_six_calibration_v3 as predecessor
require(digest(predecessor.__file__) == 'dbbbe6d8777abc737d5373d3fbd3f4de8b4246b5c0fdb5570b78697964227806',
    'Exact closed V3 component source required')
IDENT = 'V8EIGHTSTREAMSIXASYNCV1'
UNIT = 'grpo-lab-v8eightstreamsixasyncv1.service'
ALLOC_CONF = 'backend:cudaMallocAsync'
CONTRACT = {**predecessor.CONTRACT, 'allocator_backend': 'cudaMallocAsync',
    'allocator_environment_before_Torch': {'PYTORCH_CUDA_ALLOC_CONF': ALLOC_CONF},
    'allocation_policy_only': True, 'native_original4GiB_gate_reported_separately': True}


_base_execution_gate = FunctionType(predecessor.execution_gate.__code__, globals(),
    argdefs=predecessor.execution_gate.__defaults__)


def execution_gate(output, owner_path, manifest_path, rank=None):
    require('torch' not in sys.modules and os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == ALLOC_CONF
        and os.environ.get('PYTORCH_ALLOC_CONF') in (None, ALLOC_CONF),
        'Fresh pre-Torch cudaMallocAsync environment and no conflicting allocator alias required')
    return _base_execution_gate(output, owner_path, manifest_path, rank)


def worker_tree():
    tree = predecessor.worker_tree()
    imports = identities = kinds = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == 'worker':
            for index, statement in enumerate(node.body):
                if isinstance(statement, ast.Import) and [x.name for x in statement.names] == ['torch']:
                    imports += 1
                    node.body[index + 1:index + 1] = ast.parse(
                        "actual_allocator_backend = torch.cuda.memory.get_allocator_backend()\n"
                        "require(actual_allocator_backend == 'cudaMallocAsync', 'Actual imported allocator differs')\n"
                    ).body
                    break
        elif isinstance(node, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == 'GPU_uuid' for k in node.keys):
            node.keys.extend([ast.Constant('allocator_backend'), ast.Constant('allocator_import_environment')])
            node.values.extend([ast.Name(id='actual_allocator_backend', ctx=ast.Load()), ast.parse(
                "{key: os.environ.get(key) for key in ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF')}",
                mode='eval').body])
            identities += 1
        elif isinstance(node, ast.Constant) and node.value == 'V8_eight_stream_fixed_six_rank_result_v3':
            node.value = 'V8_eight_stream_fixed_six_async_rank_result_v1'
            kinds += 1
    require((imports, identities, kinds) == (1, 1, 1), 'Only allocator guard/identity and result kind may change')
    return ast.fix_missing_locations(tree)


for _name in ('memory_snapshot', 'child_command', 'wait_for_owner'):
    globals()[_name] = FunctionType(getattr(predecessor, _name).__code__, globals(),
        argdefs=getattr(predecessor, _name).__defaults__)
_scope = dict(globals())
exec(compile(worker_tree(), __file__, 'exec'), _scope)
worker = FunctionType(_scope['worker'].__code__, globals(), argdefs=predecessor.worker.__defaults__)
_main_code = predecessor.main.__code__.replace(co_consts=tuple({
    'V8_eight_stream_fixed_six_CPU_plan_v3': 'V8_eight_stream_fixed_six_async_CPU_plan_v1',
    'V8_eight_stream_fixed_six_component_result_v3': 'V8_eight_stream_fixed_six_async_component_result_v1',
}.get(value, value) if isinstance(value, str) else value for value in predecessor.main.__code__.co_consts))
main = FunctionType(_main_code, globals(), argdefs=predecessor.main.__defaults__)


if __name__ == '__main__':
    main()
