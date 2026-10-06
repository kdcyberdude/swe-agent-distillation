"""ROOT-only exact natural closure for original global8767 four-stream B/C/B."""
import struct
from types import FunctionType
import root_close_actual_V8_global8767_profile_v2 as source_stream_closure

globals().update({name: value for name, value in vars(source_stream_closure).items() if not name.startswith('__')})
IDENT = 'V8GLOBAL8767FOURSTREAM5090V2'
PACKET_SHA = 'eeeccf650c49b41a5455e210f1ca86e251f88807b899d32aa8f19acd532fdc2f'
ROOT_CHECK_SHA = 'abc7fc7f083722972e91c170034d76ad67cd8a7671776cce14bac09cde7b5627'
CASE = {'rank': 0, 'layer_type': 'full_attention', 'length': 8767,
        'query_heads': 32, 'kv_heads': 4, 'dimension': 512, 'window': None}
EXPECTED_OWNER = None
_paths = {'reports/V8_global8767_profile_v2_CPU_candidate.json': 'reports/V8_global8767_four_stream_v2_CPU_candidate.json',
          'configs/V8_global8767_profile_component_v2.json': 'configs/V8_global8767_four_stream_component_v2.json',
          'reports/V8_global8767_profile_v2_ROOT_source_check.json': 'reports/V8_global8767_four_stream_v2_ROOT_source_check.json',
          'profile': 'four_stream'}
_function = source_stream_closure.immutable_inputs
require(sum(value in _paths for value in _function.__code__.co_consts if isinstance(value, str)) == 4,
        'Exact original closure namespace/path boundaries required')
immutable_inputs = FunctionType(_function.__code__.replace(co_consts=tuple(
    _paths.get(value, value) if isinstance(value, str) else value for value in _function.__code__.co_consts)), globals())


def require_scope_closed(row, report, manifest, owner, manifest_sha):
    bound(row, report, manifest, owner, manifest_sha)
    scope = row['scope']
    require(scope['closed'] is True and scope['state_cleared'] is True
        and scope['all_streams_fenced'] is True and scope['fenced_streams'] == [True] * 4
        and scope['eligible_forwards'] == scope['eligible_backwards'] == 2
        and scope['inner_calls'] == scope['drained_calls'] == 80 and scope['max_pending_calls'] == 4
        and scope['fallback_forwards'] == 0 and scope['fallback_lengths'] == {}
        and scope['stream_handles'] == report['runs']['candidate']['readout']['stream_handles']
        and len(set(scope['stream_handles'])) == 4
        and scope['whole_model_or_policy_qualified'] is False,
        'Actual warm33 plus8767 calls, all four stream fences and cleared scope required')
    return scope


def classify(component, properties, started, report, manifest, owner, manifest_sha):
    require(component == 'four_stream', 'Only the prescribed four-stream component')
    bound(started, started, manifest, owner, manifest_sha)
    require(set(properties) == {'Result', 'ExecMainStatus'} and properties['ExecMainStatus'].isdigit(), 'Actual terminal outcome required')
    if properties != {'Result': 'success', 'ExecMainStatus': '0'}:
        if report is not None: bound(report, started, manifest, owner, manifest_sha)
        return {'classification': 'runtime_failure', 'strict_component_qualified': False, 'actual_exitcode': int(properties['ExecMainStatus'])}
    require(report is not None, 'Natural success requires actual strict result')
    bound(report, started, manifest, owner, manifest_sha)
    require(report['case'] == CASE and manifest['component_contract']['cases'] == [CASE]
        and set(report['runs']) == ORDER and set(report['checks']) == {'candidate', 'baseline_after'}
        and all(set(pair) == LABELS for pair in report['checks'].values()), 'Actual original whole8767 B/C/B and four tensors required')
    flags = [test['exact_equal'] and test['raw_bytes_exact'] for pair in report['checks'].values() for test in pair.values()]
    readout = report['runs']['candidate']['readout']
    passed = all(flags) and readout['mode'] == 'four_stable_streams_original_inner_calls' \
        and readout['calls'] == readout['drained_calls'] == 72 and readout['max_pending_calls'] == 4 \
        and readout['stream_count'] == 4 and len(set(readout['stream_handles'])) == 4 \
        and readout['original_CPU_add_order'] is True and readout['original_head_chunk'] == 4 \
        and readout['original_query_chunk'] == 1024
    require(type(report['strict_component_pass']) is bool and report['strict_component_pass'] == passed
        and report['status'] == ('strict_component_pass' if passed else 'strict_component_failed'), 'Actual strict byte/queue outcome inconsistent')
    require(all(type(value) is int and value > 0 for value in readout['stream_handles'])
        and readout['actual_overlap_measured'] is False and readout['whole_model_or_policy_qualified'] is False
        and report['whole_model_or_policy_qualified'] is False
        and report['end_to_end_50_percent_less_elapsed_verified'] is False, 'Only actual component stream and byte evidence admitted')
    for run in report['runs'].values():
        timing = run['timing']
        require(all(math.isfinite(timing[key]) and timing[key] >= 0 for key in ('forward_wall_seconds', 'backward_wall_seconds',
            'forward_CUDA_event_ms', 'backward_CUDA_event_ms'))
            and 0 <= timing['peak_allocated_bytes'] <= timing['peak_reserved_bytes'] <= 4 * 2**30
            and timing['deterministic_algorithms'] is True and timing['deterministic_warn_only'] is False,
            'Original strict COMMON timers and GPU4GiB bound required')
    for memory in [run['actual_owned_memory'] for run in report['runs'].values()] + [report['actual_owned_memory']]:
        require(memory['cgroup'] == str(Path('/sys/fs/cgroup') / owner['control_group'].lstrip('/'))
            and memory['max_bytes'] == 8 * 2**30 and 0 <= memory['current_bytes'] <= memory['peak_bytes'] <= 8 * 2**30,
            'Actual live-owner whole8GiB memory required')
    require(0 <= report['actual_peak_including_result_inspection_bytes'] <= 4 * 2**30, 'Original result GPU4GiB bound required')
    return {'classification': 'strict_component_pass' if passed else 'strict_byte_failure', 'strict_component_qualified': passed, 'actual_exitcode': 0}


def tensor_header_shapes(path):
    with path.open('rb') as stream:
        length = struct.unpack('<Q', stream.read(8))[0]
        require(0 < length <= 65536, 'Bounded actual safetensors header required')
        header = json.loads(stream.read(length))
    header.pop('__metadata__', None)
    shapes = {'forward': [1, 8767, 32, CASE['dimension']], 'dQ': [1, 32, 8767, CASE['dimension']],
        'dK': [1, CASE['kv_heads'], 8767, CASE['dimension']], 'dV': [1, CASE['kv_heads'], 8767, CASE['dimension']]}
    require(set(header) == LABELS and all(header[label]['dtype'] == 'BF16' and header[label]['shape'] == shape
        for label, shape in shapes.items()), 'Actual full BF16 FW/dQ/dK/dV header shapes required')


def completed_links(out, report):
    rows = []
    for phase, run in report['runs'].items():
        path = out / (phase + '.safetensors')
        tensor_header_shapes(path)
        require(run['raw_tensors'] == link(path), 'Actual original full B/C/B raw output bytes changed')
        rows.append(run['raw_tensors'])
    manifest, owner = load(out / 'manifest.json'), load(out / 'parent_owned_v1.json')
    path = out / 'four_stream_scope_closed_v1.json'
    require_scope_closed(load(path), report, manifest, owner, owned.sha(out / 'manifest.json'))
    require(sum(path.stat().st_size for path in out.rglob('*') if path.is_file()) <= 2 * 2**30,
        'Actual original2GiB artifact quota required')
    rows.append(link(path))
    return rows


def profile_links(out):
    path = out / 'four_stream_scope_closed_v1.json'
    return {path.name: link(path)} if path.exists() else {}


close = FunctionType(source_stream_closure.close.__code__, {**source_stream_closure.close.__globals__, **globals()})
_function = source_stream_closure.main
main = FunctionType(_function.__code__.replace(co_consts=tuple('four_stream' if value == 'profile' else value
    for value in _function.__code__.co_consts)), globals())

if __name__ == '__main__': main()
