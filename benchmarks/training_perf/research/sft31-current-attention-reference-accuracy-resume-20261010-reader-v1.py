"""Default-off captured-native gQ row scan; retained reference, no qualification."""
import argparse
import ast
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import resource
import signal
import struct
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-attention-reference-accuracy-resume-20261010-'
ENTRY = Path(__file__).resolve()
PREP = HERE / (PREFIX + 'preparation-v1.json')
PREP_SHA = '0f6b2d08ed25986aedb5184a66489f8772b59037b22ee2926b8354fd41066210'
AP = HERE / (PREFIX + 'admitted-plan-v1.json')
CHUNK = 2**20
ROWS = 64
LIMIT = 512


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'Duplicate JSON key')
        result[key] = value
    return result


def read(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def pinned(ref, budget):
    path = Path(ref['path']); size = path.stat().st_size
    require(size <= 4*2**20 and budget[0] + size <= 8*2**20, 'Small provenance byte budget')
    data = path.read_bytes(); budget[0] += len(data)
    require(len(data) == ref.get('bytes', size) and hashlib.sha256(data).hexdigest() == ref['sha256'],
            'Exact small provenance: ' + str(path))
    return data


class Counter:
    def __init__(self, maximum):
        self.maximum, self.bytes = maximum, 0

    def take(self, size):
        require(0 <= size <= self.maximum - self.bytes, 'Before-read whole-payload byte ceiling')
        self.bytes += size


class Payload:
    def __init__(self, ref, expected, counter):
        self.ref, self.counter = ref, counter
        self.stream = Path(ref['path']).open('rb')
        self.digest, self.selected_digest = hashlib.sha256(), hashlib.sha256()
        self.position = 0
        try:
            require(os.fstat(self.stream.fileno()).st_size == ref['bytes'], 'Pinned payload extent')
            prefix = self.take(8); length = struct.unpack('<Q', prefix)[0]
            require(0 < length <= 64*2**10 and length + 8 <= ref['bytes'], 'Bounded safetensors header')
            entries = json.loads(self.take(length), object_pairs_hook=unique)
            tensors = {key: value for key, value in entries.items() if key != '__metadata__'}
            require(set(tensors) == set(expected), 'Exact header tensor names')
            spans = []
            for key, value in tensors.items():
                shape, dtype = expected[key]
                require(value['shape'] == shape and value['dtype'] == dtype
                        and all(type(dim) is int and dim >= 0 for dim in shape), 'Exact tensor shape/dtype')
                begin, end = value['data_offsets']
                require(type(begin) is type(end) is int and 0 <= begin <= end
                        and end - begin == math.prod(shape)*(2 if dtype == 'BF16' else 4), 'Exact tensor offsets')
                spans.append((begin, end))
            cursor = 0
            for begin, end in sorted(spans):
                require(begin == cursor, 'Contiguous complete nonoverlapping offsets')
                cursor = end
            require(cursor + self.position == ref['bytes'], 'Complete file extent')
            self.header_bytes = self.position
            begin, end = tensors['gQ']['data_offsets']
            self.begin, self.end = self.position + begin, self.position + end
        except BaseException:
            self.stream.close()
            raise

    def take(self, size):
        self.counter.take(size)
        data = self.stream.read(size)
        require(len(data) == size, 'Complete stream read')
        self.position += size; self.digest.update(data)
        return data

    def selected(self, size):
        while self.position < self.begin:
            self.take(min(CHUNK, self.begin - self.position))
        require(self.position + size <= self.end, 'Selected gQ range bound')
        data = self.take(size); self.selected_digest.update(data)
        return data

    def finish(self, selected_sha=None):
        require(self.position == self.end, 'Complete single-pass gQ range')
        while self.position < self.ref['bytes']:
            self.take(min(CHUNK, self.ref['bytes'] - self.position))
        require(self.digest.hexdigest() == self.ref['sha256'], 'Complete payload SHA256')
        actual = self.selected_digest.hexdigest()
        require(selected_sha is None or actual == selected_sha, 'Captured gQ represented byte SHA256')
        return {'path': self.ref['path'], 'whole_bytes': self.position, 'whole_sha256': self.digest.hexdigest(),
                'gQ_file_range': [self.begin, self.end], 'gQ_sha256': actual, 'header_bytes': self.header_bytes,
                'full_file_passes': 1, 'gQ_range_passes': 1}

    def close(self):
        self.stream.close()


def row_norm(value, np):
    scale = np.max(np.abs(value), axis=1)
    normalized = np.divide(value, scale[:, None], out=np.zeros_like(value), where=scale[:, None] != 0)
    return np.sqrt(np.sum(normalized*normalized, axis=1, dtype=np.float32))*scale


def scan_pair(native, reference, shape, captured_sha):
    import numpy as np
    require(len(shape) == 4 and all(type(dim) is int and dim > 0 for dim in shape), 'Canonical BHTD geometry')
    b, heads, tokens, dim = shape
    count = b*heads*tokens; threshold = np.float32('0.01'); eps = np.finfo(np.float32).eps
    # A summation-order sensitivity marker, not a replacement tolerance or certified interval.
    gamma = np.float32((dim + 4)*eps / (1 - (dim + 4)*eps))
    heap = []; failures = zero_rows = zero_failures = borderline_rows = 0
    max_relative = np.float32(0); max_absolute = np.float32(0)
    for start in range(0, count, ROWS):
        stop = min(count, start + ROWS); size = (stop-start)*dim
        bits = np.frombuffer(native.selected(size*2), dtype='<u2')
        a = (bits.astype('<u4') << np.uint32(16)).view('<f4').reshape(-1, dim)
        ref = np.frombuffer(reference.selected(size*4), dtype='<f4').reshape(-1, dim)
        require(bool(np.isfinite(a).all() and np.isfinite(ref).all()), 'Finite native/reference gQ')
        delta = a - ref
        dn, rn, an = [row_norm(value, np) for value in (delta, ref, a)]
        require(bool(np.isfinite(dn).all() and np.isfinite(rn).all() and np.isfinite(an).all()), 'Finite FP32 row statistics')
        zero = ~np.any(ref != np.float32(0), axis=1)
        nonzero_native = np.any(a != np.float32(0), axis=1)
        ratio = np.divide(dn, rn, out=np.zeros_like(dn), where=~zero)
        require(bool(np.isfinite(ratio).all()), 'Finite nonzero-reference row ratio')
        border = (~zero) & (np.abs(ratio - threshold) <= gamma*np.maximum(ratio, threshold))
        fail = (zero & nonzero_native) | ((~zero) & (ratio > threshold))
        zero_rows += int(np.count_nonzero(zero)); zero_failures += int(np.count_nonzero(zero & nonzero_native))
        failures += int(np.count_nonzero(fail)); borderline_rows += int(np.count_nonzero(border))
        max_relative = np.maximum(max_relative, np.max(ratio)); max_absolute = np.maximum(max_absolute, np.max(np.abs(delta)))
        for row in np.flatnonzero(fail):
            index = start + int(row); token = index % tokens; head = (index // tokens) % heads; batch = index // (heads*tokens)
            rms_denominator = np.sqrt(np.float32(dim))
            record = {'row_id': [batch, head, token], 'reference_zero': bool(zero[row]),
                'relative_l2': None if zero[row] else float(ratio[row]), 'reference_l2': float(rn[row]),
                'native_l2': float(an[row]), 'difference_l2': float(dn[row]),
                'difference_rms': float(dn[row]/rms_denominator), 'reference_rms': float(rn[row]/rms_denominator),
                'max_abs_error': float(np.max(np.abs(delta[row]))), 'borderline_FP32_order_unknown': bool(border[row])}
            priority = (int(zero[row]), float(dn[row] if zero[row] else ratio[row]), -batch, -head, -token)
            item = (priority, record)
            if len(heap) < LIMIT:
                heapq.heappush(heap, item)
            elif priority > heap[0][0]:
                heapq.heapreplace(heap, item)
    rows = [item[1] for item in sorted(heap, key=lambda item: item[0], reverse=True)]
    truncated = failures > LIMIT
    return {'shape': shape, 'row_count': count, 'all_failing_rows_count': failures,
        'nonzero_reference_failing_rows_count': failures-zero_failures, 'exact_zero_reference_rows_count': zero_rows,
        'exact_zero_reference_failing_rows_count': zero_failures, 'borderline_FP32_order_rows_count': borderline_rows,
        'retained_failing_rows': rows, 'retained_row_count': len(rows), 'row_ID_selection_truncated': truncated,
        'row_ID_selection_complete': not truncated, 'all_rows_counted': True, 'max_nonzero_row_relative_l2': float(max_relative),
        'max_abs_error': float(max_absolute), 'FP32_threshold': float(threshold), 'FP32_gamma_marker': float(gamma),
        'borderline_scope': 'FP32 reduction sensitivity marker only; do not waive computed failures or declare a pass.',
        'row_sort': 'Zero-reference failures first by absolute difference L2; nonzero failures by relative L2; B,H,T ascending ties.',
        'payload_ledger': [native.finish(captured_sha), reference.finish()]}


def provenance(prep):
    budget = [0]; refs = prep['provenance']; metadata = {}
    capture = json.loads(pinned(refs['capture_provenance'], budget))
    require(capture['capture_provenance_passed'] is True and capture['root_capture_review_eligible'] is True,
            'Earned captured-native provenance')
    producer = json.loads(pinned(refs['reference_producer'], budget))
    original = json.loads(pinned(refs['original_reference_AP'], budget))
    require(original['numerical_policy'] == prep['stage1_scan']['policy'] and producer['numerical_qualified'] is False,
            'Unchanged failed/held original FP32 reference policy')
    require(original['capture_join']['root_capture_review'] == refs['capture_provenance']
            and original['capture_join']['metadata'] == refs['metadata'], 'Original reference exact captured input join')
    receipt = json.loads(pinned(original['capture_join']['outer_receipt'], budget))
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out'],
            'Actual closed native capture')
    source = pinned(refs['reference_producer_source'], budget).decode()
    function = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == 'independent_FP32')
    require(hashlib.sha256(ast.get_source_segment(source, function).encode()).hexdigest()
            == refs['original_reference_function_source_sha256'], 'Exact original reference function')
    for kind, geometry in prep['shapes'].items():
        meta = json.loads(pinned(refs['metadata'][kind], budget)); metadata[kind] = meta
        require(meta['completed'] is True and meta['kind'] == kind and meta['mode'] == 'control'
                and meta['rank'] == 1 and meta['source_repetition'] == 1 and meta['source_batch_index'] == 0
                and meta['global_target_tokens'] == 417 and meta['backend'] == 'gemma_tiled_efficient_training_v8'
                and meta['query_chunk'] == 1024 and meta['backward_query_head_chunk'] == 4
                and meta['window'] == geometry['window'] and meta['groups'] == geometry['groups']
                and meta['scaling'] == 1.0 and meta['dropout'] == 0 and meta['module_is_causal'] is True
                and meta['mask_type'] == 'TrainingMask' and meta['mask_length'] == geometry['gQ_shape'][2]
                and meta['mask_window'] == geometry['window'] and meta['source_sha256'] == original['native_v8_sha256']
                and meta['initial_adapter_sha256'] == capture['rank_proofs'][1]['initial_adapter_sha256'],
                'Exact captured-native workload/mask/precision cohort')
        require(meta['payload'] == refs['fixture_payloads'][kind]
                and meta['tensors']['gQ']['shape'] == geometry['gQ_shape']
                and meta['tensors']['gQ']['stride'] == geometry['original_gQ_stride']
                and meta['tensors']['gQ']['represented_sha256'] == geometry['captured_gQ_sha256'], 'Canonical gQ source join')
        case = next(case for case in producer['cases'] if case['kind'] == kind)
        require(case['reference'] == refs['reference_payloads'][kind], 'Reference producer payload join')
    return metadata, budget[0]


def scan(prep):
    metadata, small_bytes = provenance(prep)
    counter = Counter(prep['stage1_scan']['cost']['logical_payload_read_ceiling_bytes'])
    streams = []; pairs = {}
    try:
        for kind, meta in metadata.items():
            captured = {key: (value['shape'], 'BF16') for key, value in meta['tensors'].items()}
            expected_ref = {key: (meta['tensors'][key]['shape'], 'F32') for key in ('Y', 'gQ', 'gK', 'gV')}
            pair = []
            for role, expected in (('fixture_payloads', captured), ('reference_payloads', expected_ref)):
                stream = Payload(prep['provenance'][role][kind], expected, counter); streams.append(stream); pair.append(stream)
            pairs[kind] = pair
        results = {kind: scan_pair(*pairs[kind], geometry['gQ_shape'], geometry['captured_gQ_sha256'])
                   for kind, geometry in prep['shapes'].items()}
        require(counter.bytes == prep['stage1_scan']['cost']['exact_whole_four_file_bytes'], 'Exact four-file single-pass byte count')
        return {'status': 'CAPTURED_NATIVE_GQ_ROW_DIAGNOSTIC_COMPLETE_ALL_QUALIFICATION_HELD', 'cohort': 'Captured native control update1; not strict4/private32 or their five failing rows.',
            'cases': results, 'logical_payload_bytes_read': counter.bytes, 'small_provenance_bytes_read': small_bytes,
            'complete_payload_hashes_verified': 4, 'gQ_only_numeric_decode': True,
            'selection_complete': all(case['row_ID_selection_complete'] for case in results.values()),
            'qualification': {key: False for key in ('numerical', 'pilot', 'broader_quality', 'performance', 'hardware_limit')}}
    finally:
        for stream in streams:
            stream.close()


def admission(path):
    require(Path(path).resolve() == AP, 'Exact stage1 CPU AP')
    budget = [0]; prep = json.loads(pinned({'path': str(PREP), 'sha256': PREP_SHA}, budget)); plan = read(path)
    require(set(plan) == set(prep) | {'root_cpu_admission', 'reader_source'}
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and all(plan[key] == value for key, value in prep.items() if key not in ('default_off', 'dispatch_allowed')),
            'Protected source/cost/selection policy; stage1 only root admission')
    source = plan['reader_source']; require(source['path'] == str(ENTRY), 'Exact reader path')
    pinned(source, budget); review = json.loads(pinned(plan['root_cpu_admission'], budget))
    require(review['source_review_passed'] is True and review['reviewed_reader_sha256'] == source['sha256']
            and review['stage1_payload_scan_admitted'] is True and review['head_screen_cost_allows_reference_audit'] is True,
            'Explicit root source/cost and actual payload admission')
    require(type(review['CPU']) is int and os.sched_getaffinity(0) == {review['CPU']}
            and all(os.environ.get(key) == '1' for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')),
            'Root assigned one CPU/math1')
    return prep


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path); args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"payload_bytes_read":0,"Torch_imports":0,"GPU_calls":0}'); return
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Declared120s row scan')))
    signal.alarm(120); started = time.monotonic()
    try:
        prep = admission(args.plan)
        require(args.output == HERE/(PREFIX+'result-v1.json') and not args.output.exists(), 'Fresh exact stage1 scalar output')
        result = scan(prep); result['CPU_seconds'] = time.monotonic()-started
        data = json.dumps(result, indent=2)+'\n'
        require(len(data.encode()) <= 2**20, 'Declared1MiB row report')
        with args.output.open('x') as stream:
            stream.write(data)
    except BaseException as error:
        if args.output == HERE/(PREFIX+'result-v1.json') and not args.output.exists():
            failure = {'status': 'FAILED_OR_INCOMPLETE_CAPTURED_NATIVE_ROW_SCAN', 'selection_complete': False,
                'all_failing_rows_count': None, 'logical_payload_bytes_read': None,
                'error': {'type': type(error).__name__, 'message': str(error)},
                'scope': 'Incomplete scan; no usable row selection or numerical/quality/performance qualification.',
                'qualification': {key: False for key in ('numerical', 'pilot', 'broader_quality', 'performance', 'hardware_limit')}}
            try:
                with args.output.open('x') as stream:
                    stream.write(json.dumps(failure, indent=2)+'\n')
            except BaseException:
                pass
        raise
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    main()
