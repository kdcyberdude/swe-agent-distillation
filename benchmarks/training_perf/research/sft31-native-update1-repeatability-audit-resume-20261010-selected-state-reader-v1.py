"""Default-off, selected native update1 state diagnostics; no quality decision."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import struct
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-native-update1-repeatability-audit-resume-20261010-'
ENTRY = Path(__file__).resolve()
PREP = HERE / (PREFIX + 'selected-state-preparation-v1.json')
AP = HERE / (PREFIX + 'selected-state-admitted-plan-v1.json')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    require(Path(path).stat().st_size <= 4 * 2**20, 'Small source/metadata hash only')
    data = Path(path).read_bytes()
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def stat(path):
    value = Path(path).stat()
    return [value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns]


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'Duplicate safetensors header key')
        result[key] = value
    return result


def header(stream, size):
    prefix = stream.read(8)
    require(len(prefix) == 8, 'Complete safetensors header prefix')
    length = struct.unpack('<Q', prefix)[0]
    require(0 < length <= 2**20 and 8 + length <= size, 'Bounded header extent')
    data = stream.read(length)
    require(len(data) == length, 'Complete safetensors header')
    entries = json.loads(data, object_pairs_hook=unique)
    tensors = {key: value for key, value in entries.items() if key != '__metadata__'}
    spans = []
    for key, value in tensors.items():
        require(value['dtype'] in ('BF16', 'F32'), 'Original BF16/F32 state dtype')
        shape = value['shape']
        require(all(type(dim) is int and dim >= 0 for dim in shape), 'Integer geometry')
        begin, end = value['data_offsets']
        require(type(begin) is type(end) is int and 0 <= begin <= end,
                'Nonnegative integer offsets')
        width = 2 if value['dtype'] == 'BF16' else 4
        require(end - begin == math.prod(shape) * width, 'Exact tensor span')
        spans.append((begin, end, key))
    cursor = 0
    for begin, end, _ in sorted(spans):
        require(begin == cursor, 'Complete contiguous nonoverlapping state offsets')
        cursor = end
    require(cursor == size - 8 - length, 'Exact complete file extent')
    return tensors, 8 + length


def admission(path):
    require(Path(path).resolve() == AP, 'Exact selected-state CPU admission')
    prep, plan = read(PREP), read(path)
    require(set(plan) == set(prep) | {'root_cpu_admission'}
            and prep['default_off'] and not prep['dispatch_allowed']
            and not plan['default_off'] and plan['dispatch_allowed'], 'Explicit root admission')
    require(all(plan[key] == value for key, value in prep.items()
                if key not in ('default_off', 'dispatch_allowed', 'source_sha256')),
            'Exact slice/cost/diagnostic contract')
    review = plan['root_cpu_admission']
    require(sha(review['path']) == review['sha256'], 'Root review pin')
    approved = read(review['path'])
    require(approved['reader_source_approved'] is True
            and approved['reviewed_reader_sha256'] == sha(ENTRY), 'Exact reader source approval')
    require(plan['source_sha256'] == {**prep['source_sha256'], str(PREP): sha(PREP),
            review['path']: review['sha256']}, 'Exact CPU source closure')
    for name, digest in plan['source_sha256'].items():
        require(sha(name) == digest, 'Frozen CPU source changed: ' + name)
    return plan


def preflight(plan):
    audit = read(plan['audit']['path'])
    require(audit['status'] == 'COMPARABLE_NATIVE_PREFIX_METADATA_JOINED_GRADIENT_NORM_VARIATION_OBSERVED_ARRAYS_HELD',
            'Exact native-prefix audit scope')
    files = audit['selected_state_CPU_proposal']['files_and_named_slices']
    require(files == plan['files'] and len(files) == 12, 'Exact twelve retained local files')
    headers, header_bytes = {}, 0
    for item in files:
        metadata = Path(item['state_metadata'])
        require(sha(metadata) == audit['evidence'][str(metadata)]['sha256'], 'Pinned local state metadata')
        state = read(metadata)
        require(state['format'] == 'sft_local_adapter_adam_state_v1'
                and state['rank'] == item['rank'] and state['world_size'] == 6
                and len(state['parameter_names']) == 220 and len(state['tensors']) == 880,
                'Original 220/880 state geometry')
        path = item['tensor_file']
        require(stat(path) == plan['file_stats'][path], 'Immutable retained tensor file stat')
        with Path(path).open('rb') as stream:
            tensors, base = header(stream, item['tensor_file_bytes'])
        require(set(tensors) == set(state['tensors']), 'Complete header/metadata coverage')
        for key, value in tensors.items():
            local = state['tensors'][key]
            require(value['shape'] == local['local_shape']
                    and value['dtype'] == {'torch.bfloat16': 'BF16', 'torch.float32': 'F32'}[local['dtype']],
                    'Complete tensor dtype/shape metadata join')
        for selected in item['selected']:
            key = selected['key']; local = state['tensors'][key]
            require(tensors[key]['dtype'] == 'BF16' and tensors[key]['shape'] == selected['shape']
                    and local['parameter_name'] == selected['name']
                    and local['global_shape'] == selected['global_shape']
                    and local['placements'] == ['S(0)'] and local['mesh_ranks'] == list(range(6))
                    and local['mesh_coordinate'] == [item['rank']]
                    and tensors[key]['data_offsets'][1] - tensors[key]['data_offsets'][0] == selected['bytes'],
                    'Exact named B/firstmoment shard')
        headers[path] = (tensors, base)
        header_bytes += base
    return audit, headers, header_bytes


def run(plan):
    started = time.monotonic()
    audit, headers, header_bytes = preflight(plan)
    import numpy as np
    require(np.dtype('<f4').itemsize == 4, 'Explicit FP32 diagnostics')
    jobs = sorted({item['job'] for item in plan['files']})
    groups = {}; payload_bytes = 0
    for rank in range(6):
        pair = [next(item for item in plan['files'] if item['rank'] == rank and item['job'] == job) for job in jobs]
        for index, selected in enumerate(pair[0]['selected']):
            arrays, bits = [], []
            for item in pair:
                require(item['selected'][index] == selected, 'Matching rank-local named slices')
                path = item['tensor_file']; tensors, base = headers[path]
                begin, end = tensors[selected['key']]['data_offsets']
                with Path(path).open('rb') as stream:
                    stream.seek(base + begin); data = stream.read(end - begin)
                require(len(data) == end - begin and stat(path) == plan['file_stats'][path], 'Complete immutable selected read')
                payload_bytes += len(data)
                require(payload_bytes <= plan['maximum_selected_payload_bytes'], 'Hard selected payload budget')
                encoded = np.frombuffer(data, dtype='<u2'); bits.append(encoded)
                value = (encoded.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(selected['shape'])
                require(bool(np.isfinite(value).all()), 'Finite selected BF16 values')
                arrays.append(value)
            a, b = arrays; delta = b - a
            name = selected['name'] + ('/exp_avg' if selected['key'].startswith('optimizer_') else '/parameter')
            group = groups.setdefault(name, {'aa': np.float32(0), 'bb': np.float32(0), 'dd': np.float32(0),
                'ab': np.float32(0), 'elements': 0, 'bit_disagreements': 0, 'value_disagreements': 0,
                'row_offset': 0, 'top_rows': []})
            for key, value in (('aa', a*a), ('bb', b*b), ('dd', delta*delta), ('ab', a*b)):
                group[key] = np.float32(group[key] + np.sum(value, dtype=np.float32))
            row_l2 = np.sqrt(np.sum(delta*delta, axis=1, dtype=np.float32))
            for row in np.argsort(row_l2)[-8:]:
                group['top_rows'].append({'global_row': group['row_offset'] + int(row), 'difference_l2': float(row_l2[row])})
            group['top_rows'] = sorted(group['top_rows'], key=lambda row: row['difference_l2'], reverse=True)[:8]
            group['row_offset'] += a.shape[0]; group['elements'] += a.size
            group['bit_disagreements'] += int(np.count_nonzero(bits[0] != bits[1]))
            group['value_disagreements'] += int(np.count_nonzero(a != b))
    require(payload_bytes == plan['expected_selected_payload_bytes'], 'Exact authorized selected payload count')
    for name, group in groups.items():
        expected_rows = 8192 if '.58.' in name else 16384
        require(group.pop('row_offset') == expected_rows, 'Complete global selected shard assembly')
        aa, bb, dd, ab = [group.pop(key) for key in ('aa', 'bb', 'dd', 'ab')]
        group['relative_l2_to_earlier_native'] = float(np.sqrt(dd / aa)) if aa > 0 else None
        group['cosine'] = float(ab / np.sqrt(aa * bb)) if aa > 0 and bb > 0 else None
        group['earlier_l2'] = float(np.sqrt(aa)); group['later_l2'] = float(np.sqrt(bb))
    return {'status': 'SELECTED_NATIVE_STATE_DIAGNOSTIC_COMPLETE_ALL_QUALIFICATION_HELD',
        'comparison_order': jobs, 'named_state_diagnostics': groups, 'header_bytes_read': header_bytes,
        'selected_payload_bytes_read': payload_bytes, 'payload_file_hashes': 0, 'NumPy_version': np.__version__,
        'seconds': time.monotonic()-started,
        'scope': plan['scope'], 'no_numerical_pilot_performance_promotion': True}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"tensor_bytes_read":0,"GPU_calls":0}'); return
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Declared20s selected CPU read')))
    signal.alarm(20)
    try:
        require(os.sched_getaffinity(0) == {45} and all(os.environ.get(key) == '1' for key in
                ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')), 'Exclusive CPU45/math1')
        plan = admission(args.plan)
        require(args.output == Path(plan['result_path']), 'Exact admitted CPU result path')
        result = run(plan)
        data = json.dumps(result, indent=2) + '\n'
        require(len(data.encode()) <= 256*2**10, 'Bounded scalar report')
        args.output.write_text(data)
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    main()
