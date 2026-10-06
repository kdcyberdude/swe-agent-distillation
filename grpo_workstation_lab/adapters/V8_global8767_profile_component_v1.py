"""Held GPU5 attention B/C/B plus one untimed original V8 profiled replay."""
import ast
import inspect
import json
from types import FunctionType
import kv_accumulator8767_BCB_component_v1 as original

globals().update({key: value for key, value in vars(original).items() if not key.startswith('__')})
IDENT = 'V8GLOBAL8767PROFILE5090V1'
UNIT = 'grpo-lab-v8global8767profile5090v1.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/V8_global8767_profile_component_v1.json'
TRACE_CAP = 64 * 2**20
SUMMARY_CAP = 8 * 2**20
PROFILE_RANGE = 'V8_original8767_FW_BWD_UNTIMED'
CONTRACT = {**original.CONTRACT, 'untimed_original_profile_replays': 1,
    'profile_activities': ['CPU', 'CUDA'], 'profile_record_shapes': False,
    'profile_tensor_input_shapes_captured': False,
    'profile_scope': 'Original one-GPU component only; no NCCL/full-cycle attribution',
    'profile_comparison_reference': 'baseline_after', 'profile_timing_excluded': True,
    'profile_trace_cap_bytes': TRACE_CAP, 'profile_summary_cap_bytes': SUMMARY_CAP}


def derived_tree(name):
    """Only argv/namespace and the explicitly untimed replay extend the old body."""
    tree = ast.parse(inspect.getsource(getattr(original, name)))
    if name == 'preflight':
        ports = commands = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value == 29809:
                node.value = 29818; ports += 1
            elif isinstance(node, ast.Constant) and node.value == '--master-port=29809':
                node.value = '--master-port=29818'; commands += 1
            elif isinstance(node, ast.List):
                positions = [index for index, value in enumerate(node.elts)
                    if isinstance(value, ast.Constant) and value.value == '--manifest']
                if positions:
                    shared.require(positions == [len(node.elts) - 2], 'Original child argv boundary changed')
                    node.elts.insert(positions[0], ast.Constant('--profile'))
        shared.require(ports == commands == 1, 'Original exact port boundaries changed')
    elif name == 'run_component':
        insertions = comparisons = results = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Try):
                for index, statement in enumerate(node.body):
                    if isinstance(statement, ast.Assign) and any(isinstance(target, ast.Name)
                            and target.id == 'checks' for target in statement.targets):
                        node.body.insert(index, ast.parse('profile_result = profile_baseline_replay(\n'
                            '    baseline, values, dy, device, saved["baseline_after"], hashes)\n').body[0])
                        insertions += 1; break
            elif isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                    and target.id == 'passed' for target in node.targets) and isinstance(node.value, ast.Call):
                node.value = ast.BoolOp(ast.And(), [node.value,
                    ast.Subscript(ast.Name('profile_result', ast.Load()), ast.Constant('strict_bytes_pass'), ast.Load())])
                comparisons += 1
            elif isinstance(node, ast.Dict) and any(isinstance(key, ast.Constant)
                    and key.value == 'strict_component_pass' for key in node.keys):
                node.keys.append(ast.Constant('untimed_original_profile'))
                node.values.append(ast.Name('profile_result', ast.Load())); results += 1
        shared.require((insertions, comparisons, results) == (1, 1, 1), 'Original result boundaries changed')
    else:
        raise ValueError('Unsupported exact original body')
    return ast.fix_missing_locations(tree)


def _bound(name):
    namespace = dict(globals())
    exec(compile(derived_tree(name), str(Path(__file__).resolve()), 'exec'), namespace)
    return FunctionType(namespace[name].__code__, globals())


preflight = _bound('preflight')
execution_gate = FunctionType(original.execution_gate.__code__, globals())
memory_snapshot = FunctionType(original.memory_snapshot.__code__, globals())


def _artifact_bytes():
    return sum(path.stat().st_size for path in OUT.rglob('*') if path.is_file())


def profile_baseline_replay(baseline, values, dy, device, reference, hashes):
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function
    trace = OUT / 'original_V8_untimed_trace.json'
    summary = OUT / 'original_V8_untimed_operator_summary.json'
    shared.require(not trace.exists() and not summary.exists(), 'Create-only profile artifacts required')
    shared.require(hashes == {label: shared.tensor_sha(value) for label, value in
        zip(('Q', 'K', 'V', 'upstream'), (*values, dy))}, 'Original profile inputs changed')
    memory_before = memory_snapshot()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False,
            with_stack=False, profile_memory=False, with_flops=False) as recording:
        with record_function(PROFILE_RANGE), torch.cuda.nvtx.range(PROFILE_RANGE):
            actual, discarded_timing = measured(baseline, CASE, values, dy, device)
        memory_after_replay = memory_snapshot()
    shared.require(max(discarded_timing['peak_allocated_bytes'], discarded_timing['peak_reserved_bytes'])
        <= 4 * 2**30, 'Profile replay GPU peak exceeded original4GiB')
    del discarded_timing  # This replay is excluded from every B/C/B speed timer.
    checks = {label: byte_compare(reference[label], value) for label, value in
        zip(('forward', 'dQ', 'dK', 'dV'), actual)}
    del actual
    shared.require(hashes == {label: shared.tensor_sha(value) for label, value in
        zip(('Q', 'K', 'V', 'upstream'), (*values, dy))}, 'Original profile inputs mutated')
    operators = [{'operator': event.key, 'count': event.count,
        'self_cpu_time_total_us': event.self_cpu_time_total, 'cpu_time_total_us': event.cpu_time_total,
        'self_device_time_total_us': event.self_device_time_total, 'device_time_total_us': event.device_time_total}
        for event in recording.key_averages()]
    recording.export_chrome_trace(str(trace))
    shared.require(trace.stat().st_size <= TRACE_CAP, 'Profile trace exceeded64MiB')
    events = shared.read_json(trace)['traceEvents']
    categories = {category: sum(event.get('cat') == category for event in events)
        for category in ('kernel', 'gpu_memcpy', 'gpu_memset', 'cpu_op', 'cuda_runtime')}
    shared.require(categories['kernel'] > 0, 'Actual CUDA kernel trace required; CPU-only fallback refused')
    del events
    shared.new_json(summary, {'kind': 'original_V8_8767_untimed_operator_summary_v1',
        'range': PROFILE_RANGE, 'activities': ['CPU', 'CUDA'], 'record_shapes': False,
        'tensor_input_shapes_captured': False,
        'chrome_event_counts': categories,
        'source_bound_shape_metadata': {'case': CASE, 'query_chunk': 1024, 'last_query_chunk': 575,
            'head_chunk': 4, 'dtype': 'bfloat16', 'forward': [1, 8767, 32, 512],
            'dQ': [1, 32, 8767, 512], 'dK': [1, 4, 8767, 512], 'dV': [1, 4, 8767, 512]},
        'timing_excluded_from_BCB': True, 'operators': operators,
        'limits': 'Nested operator/event sums can overlap; no measured PCIe bytes, NCCL or full-cycle attribution'})
    shared.require(summary.stat().st_size <= SUMMARY_CAP and _artifact_bytes() <= 2 * 2**30,
        'Profile summary or original2GiB artifact bound exceeded')
    result = {'strict_bytes_pass': all(row['exact_equal'] and row['raw_bytes_exact'] for row in checks.values()),
        'checks_against_baseline_after': checks, 'timing_excluded_from_BCB': True,
        'original_baseline_replays': 1, 'input_sha256': hashes,
        'trace': {'path': str(trace), 'sha256': shared.digest(trace), 'bytes': trace.stat().st_size},
        'operator_summary': {'path': str(summary), 'sha256': shared.digest(summary), 'bytes': summary.stat().st_size},
        'actual_owned_memory_before': memory_before, 'actual_owned_memory_after_replay': memory_after_replay,
        'actual_owned_memory_after_export': memory_snapshot(), 'artifact_bytes_at_profile_export': _artifact_bytes(),
        'whole_model_or_policy_qualified': False, 'full_cycle_speed_qualified': False}
    del recording
    return result


run_component = _bound('run_component')
run = FunctionType(control.run.__code__, {**control.__dict__, '_run': run_component})


def main():
    parser = previous.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--manifest')
    args = parser.parse_args()
    if not args.profile:
        print(json.dumps({'CPU_dry_only': True, 'profile_enabled': False, 'id': IDENT,
            'optimizer_steps': 0, 'full_model_loaded': False})); return
    shared.require(args.manifest is not None, 'Owned manifest required before profiling')
    run(args.manifest)


if __name__ == '__main__': main()
