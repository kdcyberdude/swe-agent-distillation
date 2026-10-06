"""Default-dry GPU-dense preparation and six-thread sealed-range byte verification."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import CodeType, FunctionType
import launch_ROOT_shared_frozen_assigned_six_preparation_v1 as __source

globals().update({name: value for name, value in vars(__source).items() if not name.startswith('__')})
import shared_frozen_assigned_six_GPU_dense_worker_v1 as leaf

IDENT = 'SHAREDFROZENASSIGNEDSIXGPUDENSE1'
UNIT = 'grpo-lab-' + IDENT.lower() + '.service'
O = G / 'experiments' / IDENT
READY = G / 'reports/ROOT_shared_frozen_assigned_six_GPU_dense_parent_v1_CPU_preparation.json'
WORKER_READY = G / 'reports/shared_frozen_assigned_six_GPU_dense_worker_v1_CPU_preparation.json'
PREVIOUS = G / 'reports/ROOT_actual_native_CURRENT_assigned_six_preparation_cycle_qualification_v2.json'
WRITER_BACKEND = 'original_PackedQuantizationCompressor_decompress_on_assigned_CUDA_then_BF16_blocking_D2H'
HASH_BACKEND = 'six_threads_direct_SHA256_disjoint_serial_created_readonly_views'
__labels = {
    'ROOT_shared_frozen_assigned_six_preparation_parent_v1_CPU_preparation': 'ROOT_shared_frozen_assigned_six_GPU_dense_parent_v1_CPU_preparation',
    'shared_frozen_assigned_six_preparation_v1_independent_source_review': 'shared_frozen_assigned_six_GPU_dense_v1_independent_source_review',
    'shared_frozen_assigned_six_preparation_worker_v1_CPU_preparation': 'shared_frozen_assigned_six_GPU_dense_worker_v1_CPU_preparation',
    'ROOT_shared_frozen_assigned_six_preparation_manifest_v1': 'ROOT_shared_frozen_assigned_six_GPU_dense_manifest_v1',
    'shared_frozen_assigned_six_writer_result_v1': 'shared_frozen_assigned_six_GPU_dense_writer_result_v1',
    'shared_frozen_assigned_six_preparation_result_v1': 'shared_frozen_assigned_six_GPU_dense_preparation_result_v1',
    'CPU_dense_main_and_GPU_packed_thread_with_separate_region_mappings': 'GPU_dense_main_and_GPU_packed_thread_with_separate_region_mappings',
}


def __code(code):
    return code.replace(co_consts=tuple(__code(value) if isinstance(value, CodeType)
        else __labels.get(value, value) if isinstance(value, str) else value for value in code.co_consts))


for _name, _value in vars(__source).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(__source):
        _bound = FunctionType(__code(_value.__code__), globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = _bound
__writer_rows = require_writer_rows


def require_writer_rows(manifest, owner, plan, rows, hashes):
    __writer_rows(manifest, owner, plan, rows, hashes)
    c.require(all(row['dense_decompression_backend'] == WRITER_BACKEND
        and row['dense_weight_shape_device'] == 'cpu' and row['original_BF16_cast_and_blocking_D2H'] is True
        for row in rows), 'Truthful original-library GPU dense and BF16/D2H backend receipts required')


def _hash_existing_views(batch):
    # Each input is an existing immutable, disjoint range. No numpy/tobytes copy.
    try:
        return {name: hashlib.sha256(view).hexdigest() for name, view in batch}, None
    except BaseException as error:
        # Future results must not retain an exception traceback/readonly view.
        return {}, type(error).__name__ + ': ' + str(error)


def _collect_sealed_hashes(backing, plan):
    result, failures, views = {}, [], {}
    try:
        rows = assignments(plan)
        with ExitStack() as lifetime:
            # Frozen backing weak-reference bookkeeping is mutated ONLY here,
            # serially on the parent thread, before any hash thread starts.
            for name, (_, _, size) in plan['layout'].items():
                view = backing.readonly_view(name)
                views[name] = view; lifetime.callback(view.release)
                c.require(view.readonly and view.contiguous and view.nbytes == size,
                    'Exact existing sealed contiguous readonly range required')
            batches = [tuple((name, views[name]) for name in row['ranges']) for row in rows]
            with ThreadPoolExecutor(max_workers=6) as executor:
                futures = [executor.submit(_hash_existing_views, batch) for batch in batches]
                for future in futures:
                    try:
                        hashed, failure = future.result()
                        if failure: failures.append(failure)
                        else:
                            c.require(not set(result).intersection(hashed), 'Hash ranges must remain disjoint')
                            result.update(hashed)
                    except BaseException as error:
                        failures.append(type(error).__name__ + ': ' + str(error))
                # Executor context joins ALL six tasks before any view releases.
    except BaseException as error:
        failures.append(type(error).__name__ + ': ' + str(error))
    finally:
        views.clear()
    # This private frame, batches/futures and every released view die on return.
    # The public caller may then raise a string-only error before backing.close.
    return result, failures


def sealed_hashes(backing, plan):
    result, failures = _collect_sealed_hashes(backing, plan)
    c.require(not failures and set(result) == set(plan['layout']),
        'Every six-thread sealed range must hash before success: ' + '; '.join(failures))
    return result


# Same joins/seals/hash-equality/release/exception-cleanup body. Add only truthful
# result metadata; no legacy creator/result success is presented as this backend.
__tree = ast.parse(Path(__source.__file__).read_text())
__tree.body = [node for node in __tree.body if isinstance(node, ast.FunctionDef) and node.name == 'coordinator']
c.require(len(__tree.body) == 1, 'One unchanged standalone coordinator lifecycle required')
__changes = 0
for _node in ast.walk(__tree):
    if isinstance(_node, ast.Constant) and isinstance(_node.value, str):
        _node.value = __labels.get(_node.value, _node.value)
    if isinstance(_node, ast.Dict) and any(isinstance(key, ast.Constant) and key.value == 'kind'
        and isinstance(value, ast.Constant) and __labels.get(value.value, value.value) == 'shared_frozen_assigned_six_GPU_dense_preparation_result_v1'
        for key, value in zip(_node.keys, _node.values)):
        for _key, _value in {'POSTSEAL_hash_backend': HASH_BACKEND, 'POSTSEAL_hash_threads': 6,
                'POSTSEAL_views_created_serially': True, 'POSTSEAL_views_released_and_holders_dropped': True,
                'POSTSEAL_payload_copies': False, 'worker_copy_hash_payload_copies_retained': True}.items():
            _node.keys.append(ast.Constant(_key)); _node.values.append(ast.Constant(_value))
        __changes += 1
c.require(__changes == 1, 'Only one truthful standalone result-metadata addition required')
exec(compile(ast.fix_missing_locations(__tree), __file__, 'exec'), globals())


if __name__ == '__main__': main()
