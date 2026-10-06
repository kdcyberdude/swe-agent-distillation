"""One weighted six-card GEMM block per shape; default CPU dry."""
import ast
import copy
import hashlib
from pathlib import Path
from types import FunctionType, SimpleNamespace
import hardware_roofline_microbench_six_v3 as __source

if hashlib.sha256(Path(__source.__file__).read_bytes()).hexdigest() != 'fd61d2239c9299fb8137431c978424dc212828f6126a7e873819e2a9415dffa4':
    raise ValueError('Exact closed contiguous-RHS calibrator required')
globals().update({name: value for name, value in vars(__source).items() if not name.startswith('__')})
PORT = 29846
ITERATIONS = {(8192, 8192, 8192): (1600, 1600, 1000, 1000, 1000, 1500),
    (1024, 21504, 5376): (2200, 2200, 1000, 1100, 1100, 2300),
    (1024, 5376, 21504): (1600, 1600, 1000, 1100, 1000, 1600)}
_copy_timed = __source.synchronized_timed


def weighted_timed(torch, name, call, work, unit, physical_index, shape):
    if name != 'BF16_mm': return _copy_timed(torch, name, call, work, unit)
    count = ITERATIONS[shape][physical_index]
    barrier = torch.distributed.barrier
    barrier()
    for _ in range(3): call()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    barrier()
    started = stamp(); host_start = time.perf_counter(); start.record()
    for _ in range(count): call()
    end.record(); end.synchronize()
    host_seconds = time.perf_counter() - host_start; ended = stamp()
    device_seconds = start.elapsed_time(end) / 1000
    barrier()
    numerator = count * work
    return {'phase': name, 'work_per_call': work, 'work_unit': unit,
        'actual_iterations': count, 'actual_operation_numerator': numerator,
        'CUDA_event_block_seconds': device_seconds, 'host_completion_block_seconds': host_seconds,
        'CUDA_event_block_work_per_second': numerator / device_seconds,
        'CPU_Gloo_barriers_excluded_from_both_timers': True,
        'measured_blocks': 1, 'trials': [{'trial': 0, 'start': started, 'end': ended}],
        'scope': 'One prespecified weighted GEMM block; changed assignment and work quantity'}


def plan():
    return {**__source.original.plan(), 'kind': 'hardware_roofline_microbench_six_weighted_v1',
        'weighted_GEMM_iterations_by_physical_index': [
            {'shape_M_K_N': list(shape), 'iterations': list(counts)} for shape, counts in ITERATIONS.items()],
        'GEMM_measured_blocks_per_shape': 1, 'GEMM_warmups': 3, 'copy_timed_trials_unchanged': 10,
        'changed_assignment_and_work_quantity': True, 'matched_cycle_speed_claim': False,
        'timed_calls': 'GEMM fixed weighted block; copies original10 trials'}


_measure_tree = copy.deepcopy(__source._measure_tree)
_changes = 0
for _node in ast.walk(_measure_tree):
    if isinstance(_node, ast.FunctionDef) and _node.name == 'timed':
        if ast.unparse(_node.body[0]) != 'return synchronized_timed(torch, name, call, work, unit)':
            raise ValueError('Exact unchanged six-card timer call required')
        _node.body = ast.parse("return weighted_timed(torch, name, call, work, unit, physical_index, (m, k, n) if name == 'BF16_mm' else None)").body
        _changes += 1
if _changes != 1: raise ValueError('Exactly one timer binding may change')
_scope = {**__source._scope, 'weighted_timed': weighted_timed, 'plan': plan}
exec(compile(ast.fix_missing_locations(ast.Module(body=[_measure_tree], type_ignores=[])), __file__, 'exec'), _scope)


def aggregate(rows):
    if len(rows) != 6 or sorted(row['physical_index'] for row in rows) != list(range(6)):
        raise ValueError('Six distinct selected cards required')
    result = []
    for index in range(len(rows[0]['results'])):
        phases = [row['results'][index] for row in rows]
        if phases[0]['phase'] != 'BF16_mm':
            result.extend(__source.aggregate([{**row, 'results': [row['results'][index]]} for row in rows]))
            continue
        shape = tuple(phases[0][key] for key in ('M', 'K', 'N'))
        for row, phase in zip(rows, phases):
            expected = ITERATIONS[shape][row['physical_index']]
            if (tuple(phase[key] for key in ('M', 'K', 'N')) != shape or phase['measured_blocks'] != 1
                    or phase['actual_iterations'] != expected or phase['work_per_call'] != 2 * shape[0] * shape[1] * shape[2]
                    or phase['actual_operation_numerator'] != expected * phase['work_per_call']):
                raise ValueError('Actual fixed weighted iterations and FLOP numerator required')
        seconds = (max(x['trials'][0]['end']['monotonic_ns'] for x in phases)
            - min(x['trials'][0]['start']['monotonic_ns'] for x in phases)) / 1e9
        if seconds <= 0: raise ValueError('Positive actual common covering interval required')
        numerator = sum(x['actual_operation_numerator'] for x in phases)
        result.append({'phase': 'BF16_mm', 'M': shape[0], 'K': shape[1], 'N': shape[2],
            'actual_iterations_by_physical_index': [next(x for row, x in zip(rows, phases)
                if row['physical_index'] == rank)['actual_iterations'] for rank in range(6)],
            'actual_sum_FLOPs': numerator, 'common_covering_host_seconds': seconds,
            'actual_sum_FLOPs_per_common_interval_second': numerator / seconds,
            'scope': 'Single changed weighted block; launch skew included, barriers excluded; not sum medians or a matched speed claim'})
    return result


def _rebound(function):
    labels = {'hardware_roofline_microbench_six_worker_v3': 'hardware_roofline_microbench_six_weighted_worker_v1',
        'hardware_roofline_microbench_six_complete_v3': 'hardware_roofline_microbench_six_weighted_complete_v1',
        'hardware_roofline_microbench_six_v3': 'hardware_roofline_microbench_six_weighted_v1',
        '--master-port=29830': '--master-port=29846', 29830: PORT}
    constants = tuple(labels.get(x, x) if isinstance(x, (str, int)) else x for x in function.__code__.co_consts)
    bound = FunctionType(function.__code__.replace(co_consts=constants), globals(), function.__name__,
        function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return bound


original = SimpleNamespace(**{**vars(__source.original), 'plan': plan})
worker, main = _rebound(__source.worker), _rebound(__source.main)

if __name__ == '__main__': main()
