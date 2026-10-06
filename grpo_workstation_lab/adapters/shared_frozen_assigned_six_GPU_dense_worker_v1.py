"""Default-off standalone GPU dense decompression; actual byte parity unearned.

Only assigned packed/scales move to CUDA. The original library decompress and
BF16 cast remain; CPU shape and blocking D2H precede original copy/two hashes.
"""
from types import FunctionType
import shared_frozen_assigned_six_preparation_worker_v1 as __previous

globals().update({name: value for name, value in vars(__previous).items() if not name.startswith('__')})
IDENT = 'SHAREDFROZENASSIGNEDSIXGPUDENSE1'
GATE_MODULE = 'launch_ROOT_shared_frozen_assigned_six_GPU_dense_v1'
DENSE_BACKEND = 'original_PackedQuantizationCompressor_decompress_on_assigned_CUDA_then_BF16_blocking_D2H'
CONTRACT = {**__previous.CONTRACT, 'kind': 'shared_frozen_assigned_six_GPU_dense_component_v1',
    'id': IDENT, 'dense_backend': DENSE_BACKEND, 'CPU_to_CUDA_backend_byte_parity_qualified': False}
LIBRARY_SOURCE_SHA256 = {
    'benchmarks/.venv/lib/python3.12/site-packages/compressed_tensors/compressors/pack_quantized/base.py': 'a6a532a0b2ae19b7ebfb425d73776653ee8d117b3f69778f05e44e67175cfc9d',
    'benchmarks/.venv/lib/python3.12/site-packages/compressed_tensors/compressors/pack_quantized/helpers.py': '8619308666eba5e8a442d1647c34b6b5f9716b13ed2051ed17fb1ea683b0db72',
    'benchmarks/.venv/lib/python3.12/site-packages/compressed_tensors/quantization/lifecycle/forward.py': '37b21c5c383a4d592023dfd1f8ed9755a80b26e16585f4c2c4c3839803e2e98f',
    'benchmarks/.venv/lib/python3.12/site-packages/compressed_tensors/quantization/lifecycle/forward_helpers.py': '8b3399fda143cc249c231e291d938c987a7da4793eeae35b3136b3390bbde6c8',
    'benchmarks/.venv/lib/python3.12/site-packages/compressed_tensors/quantization/utils/helpers.py': '7bdea7dd218f314249f19d72ca8b707de78284b989b05b2f3778b6b065dce91f'}
_REPLACEMENTS = {
    'ROOT_shared_frozen_assigned_six_preparation_manifest_v1': 'ROOT_shared_frozen_assigned_six_GPU_dense_manifest_v1',
    'shared_frozen_assigned_six_writer_result_v1': 'shared_frozen_assigned_six_GPU_dense_writer_result_v1',
    'CPU_dense_main_and_GPU_packed_thread_with_separate_region_mappings':
        'GPU_dense_main_and_GPU_packed_thread_with_separate_region_mappings',
    'shared_frozen_assigned_six_preparation_CPU_dry_v1': 'shared_frozen_assigned_six_GPU_dense_CPU_dry_v1'}
for _name, _value in vars(__previous).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(__previous):
        _constants = tuple(_REPLACEMENTS.get(v, v) if isinstance(v, str) else v for v in _value.__code__.co_consts)
        _bound = FunctionType(_value.__code__.replace(co_consts=_constants), globals(),
            _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = _bound
_original_execution_gate = execution_gate


def execution_gate(path, rank):
    bundle = _original_execution_gate(path, rank)
    require(all(bundle['manifest']['source_sha256'].get(name) == expected and digest(ROOT / name) == expected
        for name, expected in LIBRARY_SOURCE_SHA256.items()), 'Exact original device-generic library source required before Torch')
    return bundle


def gpu_dense_tree(original):
    """One iterator and explicit transfer/timing seams; library/math line unchanged."""
    tree = ast.parse(original); counts = {'iterator': 0, 'packed': 0, 'value': 0}
    for node in ast.walk(tree):
        if not isinstance(node, ast.For) or ast.unparse(node.iter) != "plan['specs'].items()": continue
        node.iter = ast.parse('assigned_specs(plan).items()', mode='eval').body; counts['iterator'] += 1
        body = []
        for statement in node.body:
            if isinstance(statement, ast.Assign) and ast.unparse(statement).startswith('packed = '):
                body.append(statement); counts['packed'] += 1
                body += ast.parse("""
require(packed['weight_shape'].device.type == 'cpu', 'Original shape remains CPU')
_transfer_start = time.monotonic_ns()
packed['weight_packed'] = packed['weight_packed'].to(device=assigned_dense_device, non_blocking=False)
packed['weight_scale'] = packed['weight_scale'].to(device=assigned_dense_device, non_blocking=False)
timings['GPU_H2D_submission_and_block_ns'] += time.monotonic_ns() - _transfer_start
""").body
            elif isinstance(statement, ast.Assign) and ast.unparse(statement) == \
                    "value = PackedQuantizationCompressor.decompress(packed, scheme)['weight'].to(dtype=torch.bfloat16)":
                body += ast.parse('_decompress_start = time.monotonic_ns()').body
                body.append(statement); counts['value'] += 1
                body += ast.parse("""
timings['GPU_decompress_CPU_submission_ns'] += time.monotonic_ns() - _decompress_start
_D2H_start = time.monotonic_ns()
value = value.to(device='cpu', non_blocking=False)
timings['blocking_D2H_ns'] += time.monotonic_ns() - _D2H_start
""").body
            else: body.append(statement)
        node.body = body
    require(counts == {'iterator': 1, 'packed': 1, 'value': 1}, 'Exact original one-projection decompression source seam required')
    return ast.fix_missing_locations(tree)


def creator_functions(provider, rank, timings):
    dense, packed = __previous.creator_functions(provider, rank, timings)
    for key in ('GPU_H2D_submission_and_block_ns', 'GPU_decompress_CPU_submission_ns', 'blocking_D2H_ns'):
        timings[key] = 0
    namespace = {**dense.__globals__, 'assigned_dense_device': provider.torch.device('cuda', rank),
        'timings': timings, 'time': time}
    exec(compile(gpu_dense_tree(inspect.getsource(provider.build_dense_creator)), __file__, 'exec'), namespace)
    return namespace['build_dense_creator'], packed


_branch_tree = ast.parse(inspect.getsource(__previous.build_assigned_branches)); _changes = 0
for _node in ast.walk(_branch_tree):
    if isinstance(_node, ast.If) and ast.unparse(_node.test) == "region == 'dense'":
        require(len(_node.body) == 1 and ast.unparse(_node.body[0]) ==
            "hashes = dense_fn(creator, plan, provider.native.BASE)['tensor_sha256']", 'Original dense dispatch changed')
        _node.body = [ast.With(items=[ast.withitem(ast.parse('torch.cuda.device(device)', mode='eval').body)], body=_node.body)]
        _changes += 1
require(_changes == 1, 'Only explicit dense CUDA device context changes branch dispatch')
exec(compile(ast.fix_missing_locations(_branch_tree), __file__, 'exec'), globals())
_original_write_result = write_result


def write_result(artifact, rank, row):
    row['dense_decompression_backend'] = DENSE_BACKEND
    row['dense_weight_shape_device'] = 'cpu'
    row['original_BF16_cast_and_blocking_D2H'] = True
    row['GPU_decompress_timing_scope'] = 'CPU_submission_only; blocking_D2H includes completion wait; no isolated CUDA kernel timing'
    return _original_write_result(artifact, rank, row)


if __name__ == '__main__': main()
