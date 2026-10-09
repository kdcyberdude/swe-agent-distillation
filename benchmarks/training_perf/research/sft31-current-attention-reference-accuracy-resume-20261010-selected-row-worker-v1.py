"""Held captured-native two-row reference diagnostic; exact dyadic dots, Decimal."""
import argparse
from array import array
from decimal import Decimal, localcontext, Underflow, Subnormal, Clamped
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-attention-reference-accuracy-resume-20261010-'
ENTRY = Path(__file__).resolve()
PREP = HERE/(PREFIX+'selected-row-preparation-v1.json')
AP = HERE/(PREFIX+'selected-row-admitted-plan-v1.json')
RESULT = HERE/(PREFIX+'selected-row-result-v1.json')
ROWS = [[0, 21, 1298], [0, 1, 989]]
PRECISIONS = [80, 120]
QUALIFICATION = {key: False for key in ('numerical', 'pilot', 'broader_quality', 'performance', 'hardware_limit')}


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
    require(Path(path).stat().st_size <= 4*2**20, 'Small JSON only')
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def pin(path):
    data = Path(path).read_bytes()
    require(len(data) <= 4*2**20, 'Small source/metadata pin only')
    return {'path': str(path), 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def load_reader(ref, budget):
    size = Path(ref['path']).stat().st_size
    require(size <= 4*2**20 and budget[0]+size <= 8*2**20, 'Small source budget')
    data = Path(ref['path']).read_bytes(); budget[0] += len(data)
    require(len(data) == ref['bytes'] and hashlib.sha256(data).hexdigest() == ref['sha256'], 'Frozen stage1 source')
    spec = importlib.util.spec_from_file_location('captured_native_frozen_row_reader', ref['path'])
    module = importlib.util.module_from_spec(spec)
    # Compile the verified bytes rather than reopen the source through a loader.
    exec(compile(data, ref['path'], 'exec'), module.__dict__)
    return module


def provenance(plan):
    budget = [0]; old = load_reader(plan['dependencies']['stage1_reader'], budget)
    docs = {key: json.loads(old.pinned(ref, budget)) for key, ref in plan['dependencies'].items() if key != 'stage1_reader'}
    original, stage1, receipt = docs['original_preparation'], docs['stage1_result'], docs['stage1_receipt']
    require(receipt['exit_code'] == 0 and receipt['output'] == plan['dependencies']['stage1_result']
            and receipt['source'] == plan['dependencies']['stage1_reader']
            and receipt['AP'] == plan['dependencies']['stage1_AP']
            and receipt['root_admission'] == plan['dependencies']['stage1_root_admission'], 'Actual closed stage1 joins')
    expected_command = ['taskset', '-c', '43', 'env', 'OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
        '/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python', receipt['source']['path'], '--run', '--plan',
        receipt['AP']['path'], '--output', receipt['output']['path']]
    require(receipt['command'] == expected_command and receipt['GPU_calls'] == receipt['training_updates'] == 0, 'Stage1 actual command/scope')
    stage1_AP, review = docs['stage1_AP'], docs['stage1_root_admission']
    require(set(stage1_AP) == set(original)|{'root_cpu_admission', 'reader_source'}
            and all(stage1_AP[key] == value for key, value in original.items() if key not in ('default_off', 'dispatch_allowed'))
            and stage1_AP['default_off'] is False and stage1_AP['dispatch_allowed'] is True
            and stage1_AP['reader_source'] == receipt['source'] and stage1_AP['root_cpu_admission'] == receipt['root_admission']
            and review['source_review_passed'] is review['stage1_payload_scan_admitted'] is True
            and review['reviewed_reader_sha256'] == receipt['source']['sha256'], 'Exact prior admitted preparation')
    require(stage1['selection_complete'] is True and stage1['complete_payload_hashes_verified'] == 4
            and stage1['logical_payload_bytes_read'] == 945686448 and not any(stage1['qualification'].values()), 'Completed captured-native-only stage1')
    selected = [row for row in stage1['cases']['global']['retained_failing_rows'] if not row['reference_zero']][:2]
    require([row['row_id'] for row in selected] == ROWS == plan['rows']
            and all(row['relative_l2'] > 0.01 for row in selected), 'Exact selected nonzero captured-native rows')
    metadata, additional = old.provenance(original); budget[0] += additional
    require(budget[0] <= 8*2**20, 'Complete small source/provenance budget')
    require(plan['fixture'] == original['provenance']['fixture_payloads']['global']
            and plan['reference'] == original['provenance']['reference_payloads']['global']
            and plan['precision_digits'] == PRECISIONS and original['shapes']['global']['groups'] == 8
            and original['shapes']['global']['window'] is None and original['shapes']['global']['scaling'] == 1.0,
            'Original represented input/GQA/causal/scaling contract')
    return metadata['global'], stage1['cases']['global']['payload_ledger'][1]['gQ_sha256'], budget[0]


def selected_ranges(meta, rows, reference=False):
    selections = {}
    dim, tokens, heads = meta['tensors']['Q']['shape'][3], meta['mask_length'], meta['tensors']['Q']['shape'][1]
    for index, (batch, head, token) in enumerate(rows):
        require(batch == 0 and 0 <= head < heads and 0 <= token < tokens, 'Selected row coordinates')
        row = (head*tokens+token)*dim
        if reference:
            selections[f'{index}.reference_gQ'] = ('gQ', row*4, dim*4)
        else:
            for name in ('Q', 'gQ'):
                selections[f'{index}.{name}'] = (name, row*2, dim*2)
            selections[f'{index}.gO'] = ('gO', (token*heads+head)*dim*2, dim*2)
            kv = head//meta['groups']
            for name in ('K', 'V'):
                selections[f'{index}.{name}'] = (name, kv*tokens*dim*2, (token+1)*dim*2)
    return selections


def extract(ref, expected, selections, counter, represented=None):
    buffers = {key: bytearray() for key in selections}; whole = hashlib.sha256()
    with Path(ref['path']).open('rb') as stream:
        require(os.fstat(stream.fileno()).st_size == ref['bytes'], 'Pinned complete payload extent')
        def take(size):
            counter.take(size); data = stream.read(size)
            require(len(data) == size, 'Complete sequential read'); whole.update(data); return data
        length = struct.unpack('<Q', take(8))[0]
        require(0 < length <= 65536 and length+8 <= ref['bytes'], 'Bounded safetensors header')
        header = json.loads(take(length), object_pairs_hook=unique)
        tensors = {key: value for key, value in header.items() if key != '__metadata__'}
        require(set(tensors) == set(expected), 'Exact tensor names')
        spans = {}; cursor = 0
        for key, value in tensors.items():
            shape, dtype = expected[key]; begin, end = value['data_offsets']
            require(value['shape'] == shape and value['dtype'] == dtype and all(type(d) is int and d >= 0 for d in shape)
                    and type(begin) is type(end) is int and 0 <= begin <= end
                    and end-begin == math.prod(shape)*(2 if dtype == 'BF16' else 4), 'Exact geometry/dtype/offsets')
            spans[key] = (begin, end)
        for begin, end in sorted(spans.values()):
            require(begin == cursor, 'Contiguous complete nonoverlapping offsets'); cursor = end
        require(cursor+8+length == ref['bytes'], 'Complete header/file extent')
        ranges = {}
        for label, (name, offset, size) in selections.items():
            begin, end = spans[name]
            require(type(offset) is type(size) is int and 0 <= offset <= offset+size <= end-begin, 'Selected range bounds')
            ranges[label] = (begin+offset, begin+offset+size)
        hashes = {key: hashlib.sha256() for key in spans}; position = 0
        while position < cursor:
            data = take(min(2**20, cursor-position)); stop = position+len(data)
            for key, (begin, end) in spans.items():
                lo, hi = max(position, begin), min(stop, end)
                if lo < hi:
                    hashes[key].update(memoryview(data)[lo-position:hi-position])
            for label, (begin, end) in ranges.items():
                lo, hi = max(position, begin), min(stop, end)
                if lo < hi:
                    buffers[label].extend(memoryview(data)[lo-position:hi-position])
            position = stop
        require(whole.hexdigest() == ref['sha256'], 'Fresh complete payload SHA256')
        if represented:
            require(all(hashes[key].hexdigest() == digest for key, digest in represented.items()), 'Represented tensor byte SHA256')
        ledger = {'path': ref['path'], 'whole_bytes': ref['bytes'], 'whole_sha256': whole.hexdigest(), 'full_file_passes': 1,
            'header_bytes': 8+length, 'selected_numeric_bytes': sum(len(value) for value in buffers.values()),
            'selected_ranges': {label: {'file_range': [begin+8+length, end+8+length], 'bytes': len(buffers[label]),
                'sha256': hashlib.sha256(buffers[label]).hexdigest()} for label, (begin, end) in ranges.items()}}
        return buffers, ledger


@lru_cache(maxsize=65536)
def bf16_integer(bits):
    exponent, fraction = (bits>>7)&255, bits&127
    require(exponent != 255, 'Finite represented BF16')
    value = fraction if exponent == 0 else (128+fraction) << (exponent-1)
    return -value if bits&32768 else value


def dyadic(integer, exponent):
    # Exact Decimal construction; context precision never rounds this conversion.
    coefficient = abs(integer)*(5**(-exponent)) if exponent < 0 else abs(integer)<<exponent
    return Decimal((int(integer < 0), tuple(map(int, str(coefficient))), min(exponent, 0)))


@lru_cache(maxsize=65536)
def bf16_decimal(bits):
    return Decimal('-0') if bits == 32768 else dyadic(bf16_integer(bits), -133)


def bf16_bits(data):
    require(len(data)%2 == 0, 'Complete BF16 elements')
    value = array('H'); value.frombytes(data)
    if sys.byteorder != 'little':
        value.byteswap()
    for bits in value:
        bf16_integer(bits)
    return value


def fp32_decimal(data):
    result = []
    for (bits,) in struct.iter_unpack('<I', data):
        exponent, fraction = (bits>>23)&255, bits&((1<<23)-1)
        require(exponent != 255, 'Finite represented FP32 reference')
        if not exponent and not fraction:
            result.append(Decimal('-0') if bits>>31 else Decimal(0)); continue
        coefficient, power = (fraction, -149) if exponent == 0 else ((1<<23)+fraction, exponent-150)
        result.append(dyadic(-coefficient if bits>>31 else coefficient, power))
    return result


def contractions(q, incoming, keys, values, dim):
    require(len(q) == len(incoming) == dim and len(keys) == len(values) and len(keys)%dim == 0, 'Row contraction geometry')
    qn = [bf16_integer(bits) for bits in q]; gn = [bf16_integer(bits) for bits in incoming]
    scores, a = [], []
    for start in range(0, len(keys), dim):
        scores.append(dyadic(sum(x*bf16_integer(y) for x, y in zip(qn, keys[start:start+dim])), -266))
        a.append(dyadic(sum(x*bf16_integer(y) for x, y in zip(gn, values[start:start+dim])), -266))
    return scores, a


def norm(values):
    return sum((value*value for value in values), Decimal(0)).sqrt()


def higher_row(scores, a, keys, dim, precision):
    with localcontext() as context:
        context.prec = precision; context.Emax = 999999; context.Emin = -999999
        context.traps[Underflow] = context.traps[Subnormal] = context.traps[Clamped] = True
        maximum = max(scores); exponential = [(score-maximum).exp() for score in scores]
        require(all(value.is_finite() and value > 0 for value in exponential), 'Decimal tail/finite uncertainty')
        total = sum(exponential, Decimal(0)); p = [value/total for value in exponential]
        u = sum((prob*value for prob, value in zip(p, a)), Decimal(0))
        ds = [prob*(value-u) for prob, value in zip(p, a)]
        gradient, absolute_terms = [Decimal(0)]*dim, [Decimal(0)]*dim
        for token, weight in enumerate(ds):
            for component, bits in enumerate(keys[token*dim:(token+1)*dim]):
                term = weight*bf16_decimal(bits)
                gradient[component] += term; absolute_terms[component] += abs(term)
        require(all(value.is_finite() for value in gradient), 'Finite higher-reference row')
        magnitude = norm(gradient)
        return gradient, {'precision_digits': precision, 'max_probability': str(max(p)), 'probability_sum': str(sum(p, Decimal(0))),
            'score_min': str(min(scores)), 'score_max': str(maximum), 'u': str(u), 'gradient_l2': str(magnitude),
            'weighted_terms_cancellation_ratio': str(norm(absolute_terms)/magnitude) if magnitude else None,
            'convergence_scope': 'Rounded Decimal nonlinear/reductions; diagnostic, not a certified interval.'}


def compare(actual, reference, precision):
    with localcontext() as context:
        context.prec = precision
        require(len(actual) == len(reference), 'Matched selected vectors')
        delta = [x-y for x, y in zip(actual, reference)]; rn, dn = norm(reference), norm(delta)
        relative = dn/rn if rn else None
        return {'reference_l2': str(rn), 'difference_l2': str(dn), 'max_abs': str(max(map(abs, delta))),
            'relative_l2': str(relative) if relative is not None else None,
            'exact_reference_zero': not any(reference), 'exact_zero_row_failure': not any(reference) and any(actual),
            'unchanged_0_01_row_failure_diagnostic': relative > Decimal('0.01') if relative is not None else None,
            'different_coordinates': sum(x != y for x, y in zip(actual, reference)),
            'coordinate_predicate': 'UNKNOWN: original whole-component FP32 gQ RMS not retained; selected-row RMS is not substituted.'}


def run(plan):
    meta, reference_gq_sha, small_bytes = provenance(plan)
    budget = [small_bytes]; module = load_reader(plan['dependencies']['stage1_reader'], budget)
    small_bytes = budget[0]
    counter = module.Counter(plan['cost']['whole_payload_read_ceiling_bytes'])
    native_expected = {key: (value['shape'], 'BF16') for key, value in meta['tensors'].items()}
    reference_expected = {key: (meta['tensors'][key]['shape'], 'F32') for key in ('Y', 'gQ', 'gK', 'gV')}
    native, native_ledger = extract(plan['fixture'], native_expected, selected_ranges(meta, ROWS), counter,
        {key: value['represented_sha256'] for key, value in meta['tensors'].items()})
    reference, reference_ledger = extract(plan['reference'], reference_expected, selected_ranges(meta, ROWS, True), counter, {'gQ': reference_gq_sha})
    selected_bytes = native_ledger['selected_numeric_bytes']+reference_ledger['selected_numeric_bytes']
    require(counter.bytes == plan['cost']['exact_whole_two_file_bytes']
            and selected_bytes == plan['cost']['exact_selected_numeric_bytes']
            and selected_bytes <= plan['cost']['selected_numeric_bytes_ceiling'], 'Declared new full integrity and selected budgets')
    results = []
    for index, row in enumerate(ROWS):
        dim = meta['tensors']['Q']['shape'][3]
        bits = {name: bf16_bits(native[f'{index}.{name}']) for name in ('Q', 'gO', 'K', 'V', 'gQ')}
        scores, a = contractions(bits['Q'], bits['gO'], bits['K'], bits['V'], dim)
        actual = [bf16_decimal(value) for value in bits['gQ']]; retained = fp32_decimal(reference[f'{index}.reference_gQ'])
        outputs = [higher_row(scores, a, bits['K'], dim, precision) for precision in PRECISIONS]
        results.append({'row_id': row, 'KV_head': row[1]//8, 'valid_key_tokens': [0, row[2]],
            'signed_zero_BF16_counts': {name: {'positive': value.count(0), 'negative': value.count(32768)} for name, value in bits.items()},
            'signed_zero_FP32_reference_counts': {'negative': sum(value.is_zero() and value.is_signed() for value in retained),
                'positive': sum(value.is_zero() and not value.is_signed() for value in retained)},
            'precisions': [{'diagnostics': auxiliary, 'gQ_decimal': list(map(str, gradient)),
                'native_vs_higher': compare(actual, gradient, precision), 'retained_FP32_vs_higher': compare(retained, gradient, precision)}
                for precision, (gradient, auxiliary) in zip(PRECISIONS, outputs)],
            'precision_80_vs_120': compare(outputs[0][0], outputs[1][0], 120),
            'old_captured_native_FP32_row_failure_retained': True})
    return {'status': 'CAPTURED_NATIVE_TWO_ROW_DECIMAL_DIAGNOSTIC_COMPLETE_QUALIFICATION_HELD',
        'cohort': 'Captured native control update1; not strict4/private32 or their row IDs.', 'rows': results,
        'payload_ledger': [native_ledger, reference_ledger], 'logical_payload_bytes_read': counter.bytes,
        'selected_numeric_bytes': selected_bytes, 'small_provenance_bytes_read': small_bytes,
        'reference_convergence_is_not_certified_interval': True, 'unchanged_old_coordinate_gate_remains_held': True,
        'qualification': QUALIFICATION}


def admission(path):
    require(path == AP, 'Exact stage2 CPU AP path')
    preparation, plan = read(PREP), read(path)
    require(set(plan) == set(preparation)|{'root_cpu_admission'} and plan['default_off'] is False
            and plan['dispatch_allowed'] is True
            and all(plan[key] == value for key, value in preparation.items() if key not in ('default_off', 'dispatch_allowed')),
            'Protected new selected-row preparation')
    review_ref = plan['root_cpu_admission']; review = read(review_ref['path'])
    require(pin(review_ref['path']) == review_ref and review['source_review_passed'] is True
            and review['reviewed_worker_sha256'] == pin(ENTRY)['sha256']
            and review['reviewed_preparation_sha256'] == pin(PREP)['sha256']
            and plan['source'] == pin(ENTRY) and review['stage2_payload_and_reference_admitted'] is True
            and review['cost'] == plan['cost'] and type(review['CPU']) is int and review['CPU'] == plan['cost']['CPU']
            and os.sched_getaffinity(0) == {review['CPU']}
            and all(os.environ.get(key) == '1' for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')),
            'Explicit root source/full-integrity/reference cost and CPU admission')
    return plan


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path); args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"payload_bytes_read":0,"reference_calls":0,"GPU_calls":0}'); return
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Declared120s selected-row reference')))
    signal.alarm(120); started = time.monotonic()
    try:
        plan = admission(args.plan)
        require(args.output == RESULT and not RESULT.exists(), 'Fresh exact stage2 scalar report')
        result = run(plan); result['CPU_seconds'] = time.monotonic()-started
        data = json.dumps(result, indent=2)+'\n'; require(len(data.encode()) <= 2**20, 'Declared1MiB report')
        with RESULT.open('x') as stream:
            stream.write(data)
    except BaseException as error:
        if args.output == RESULT and not RESULT.exists():
            failure = {'status': 'UNKNOWN_INCOMPLETE_SELECTED_ROW_REFERENCE', 'error': {'type': type(error).__name__, 'message': str(error)},
                'logical_payload_bytes_read': None, 'cohort': 'Captured native only; no usable higher-reference conclusion.', 'qualification': QUALIFICATION}
            try:
                with RESULT.open('x') as stream:
                    stream.write(json.dumps(failure, indent=2)+'\n')
            except BaseException:
                pass
        raise
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    main()
