"""Exact BF16 product sums for retained rounding-midpoint diagnostics.

The integer lattice is 2**-266, the smallest product of two finite BF16 values.
This reference audit never changes the original strict or empirical gates.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import struct
import threading
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def rne_dyadic(numerator, power=-266):
    """Round the exact signed integer * 2**power directly to BF16 bits."""
    if numerator == 0:
        return 0
    sign, value = (0x8000 if numerator < 0 else 0), abs(numerator)
    exponent = value.bit_length() - 1 + power
    if exponent > 127:
        return sign | 0x7f80
    step = max(-133, exponent - 7)
    shift = step - power
    if shift > 0:
        quotient, remainder = divmod(value, 1 << shift)
        halfway = 1 << (shift - 1)
        quotient += remainder > halfway or (remainder == halfway and quotient % 2 == 1)
    else:
        quotient = value << -shift
    if exponent < -126:
        return sign | quotient  # 128 promotes to the minimum normal value.
    if quotient == 256:
        quotient, exponent = 128, exponent + 1
    return sign | (0x7f80 if exponent > 127 else ((exponent + 127) << 7) | (quotient - 128))


def bf16_parts(bits):
    exponent, fraction = (bits >> 7) & 255, bits & 127
    if exponent == 255:
        raise ValueError('The exact reference requires finite BF16 operands')
    mantissa = fraction if exponent == 0 else fraction + 128
    return (-mantissa if bits & 0x8000 else mantissa), (-133 if exponent == 0 else exponent - 134)


def exact_product_columns(coefficients, operands):
    """Exact dot and absolute-product sums from uint16 BF16 bits, N by F.

    Integer exponent buckets fit int64 for at most8192 terms (8192*255**2).
    Buckets are shifted and combined as Python integers, without overflow.
    """
    import numpy as np
    a, b = np.asarray(coefficients), np.asarray(operands)
    if (a.dtype != np.dtype('uint16') or b.dtype != np.dtype('uint16')
            or a.ndim != 1 or b.ndim != 2 or b.shape[0] != len(a) or not 0 < len(a) <= 8192):
        raise ValueError('Expected represented uint16 BF16 coefficient N and operand N,F arrays')
    if np.any(((a >> 7) & 255) == 255) or np.any(((b >> 7) & 255) == 255):
        raise ValueError('Nonfinite BF16 operand')
    active = (a & 0x7fff) != 0
    a, b = a[active], b[active]
    def parts(x):
        e = ((x >> 7) & 255).astype(np.int64)
        m = (x & 127).astype(np.int64) + np.where(e == 0, 0, 128)
        return m * np.where((x & 0x8000) != 0, -1, 1), np.where(e == 0, -133, e - 134)
    ma, ea = parts(a)
    mb, eb = parts(b)
    products, powers = ma[:, None] * mb, ea[:, None] + eb
    signed, absolute = [0] * b.shape[1], [0] * b.shape[1]
    for power in np.unique(powers):
        bucket = np.where(powers == power, products, 0)
        sums = bucket.sum(axis=0, dtype=np.int64)
        totals = np.abs(bucket).sum(axis=0, dtype=np.int64)
        for column, (value, total) in enumerate(zip(sums, totals)):
            signed[column] += int(value) << (int(power) + 266)
            absolute[column] += int(total) << (int(power) + 266)
    return {'signed_numerators': signed, 'absolute_product_numerators': absolute,
            'reference64': [math.ldexp(float(n), -266) for n in signed],
            'sum_absolute_products64': [math.ldexp(float(n), -266) for n in absolute],
            'correct_bf16_bits': [rne_dyadic(n) for n in signed]}


def self_test():
    from fractions import Fraction
    import numpy as np
    fixed = 0
    for bits in range(65536):
        if ((bits >> 7) & 255) == 255 or bits == 0x8000:
            continue
        m, p = bf16_parts(bits)
        assert rne_dyadic(m, p) == bits
        fixed += 1
    cases = [(1 << 132, 0), (3 << 132, 2), (-(1 << 132), 0x8000),
             (255 << 132, 0x80), ((1 << 266) + (1 << 258), 0x3f80),
             ((1 << 266) + (1 << 258) + 1, 0x3f81),
             ((1 << 266) + 3 * (1 << 258), 0x3f82),
             (511 << 385, 0x7f80), ((511 << 385) - 1, 0x7f7f)]
    for value, expected in cases:
        assert rne_dyadic(value) == expected
    a = np.array([0x3f80, 0xbf80, 0x0001, 0x8000], dtype=np.uint16)
    b = np.array([[0x3f80, 0xbf80], [0x3f80, 0xbf80],
                  [0x0001, 0x8001], [0x7f7f, 0x0001]], dtype=np.uint16)
    actual = exact_product_columns(a, b)
    for column in range(2):
        terms = []
        for left, right in zip(a, b[:, column]):
            x, px = bf16_parts(int(left)); y, py = bf16_parts(int(right))
            terms.append(Fraction(x * y) * Fraction(2) ** (px + py))
        assert Fraction(actual['signed_numerators'][column], 1 << 266) == sum(terms)
        assert Fraction(actual['absolute_product_numerators'][column], 1 << 266) == sum(map(abs, terms))
    assert actual['signed_numerators'] == [1, -1]
    try:
        exact_product_columns(np.array([0x7f80], dtype=np.uint16), np.array([[0]], dtype=np.uint16))
        raise AssertionError('Accepted infinity')
    except ValueError:
        pass
    return {'finite_BF16_fixed_points': fixed, 'edge_cases': len(cases),
            'exact_cancellation_subnormal_product_and_absolute_sum': True,
            'direct_midpoint_avoids_FP64_double_rounding': True, 'nonfinite_rejected': True}


def tensor(path, name):
    import numpy as np
    with Path(path).open('rb') as stream:
        length = struct.unpack('<Q', stream.read(8))[0]
        if not 0 < length <= 1 << 20:
            raise ValueError('Unbounded safetensors header')
        header = json.loads(stream.read(length)); spec = header[name]
        start, end = spec['data_offsets']; stream.seek(8 + length + start)
        data = stream.read(end - start)
    dtype = {'BF16': '<u2', 'F64': '<f8'}[spec['dtype']]
    return np.frombuffer(data, dtype=dtype).reshape(spec['shape'])


def audit(calibration):
    source = json.loads(Path(calibration).read_text())
    if source['original_strict_dQ_qualified'] or source['empirically_qualified']:
        raise ValueError('Expected unchanged strict failure and calibration-only evidence')
    cases = []
    for case in source['cases']:
        proof = case['proof']; path = proof['path']
        if sha(path) != proof['sha256']:
            raise ValueError('Retained proof changed')
        matrix, operand, reference = [tensor(path, key) for key in ('matrix16_selected', 'operand16', 'reference64')]
        results = []
        for head, query, feature in case['conditional_FP64_midpoint_ambiguities']:
            row = case['calibration_rows'].index(query)
            exact = exact_product_columns(matrix[head, row], operand[head, :, feature:feature + 1])
            retained = float(reference[head, row, feature]); n, d = retained.as_integer_ratio()
            old_bits = rne_dyadic(n, -(d.bit_length() - 1)); bits = exact['correct_bf16_bits'][0]
            results.append({'coordinate': [head, query, feature], 'exact_numerator_2pow_minus266': str(exact['signed_numerators'][0]),
                'correctly_rounded_exact_reference64': exact['reference64'][0], 'retained_reference64': retained,
                'retained_reference64_exactly_reproduced': retained == exact['reference64'][0],
                'exact_BF16_RNE_bits': bits, 'retained_FP64_RNE_bits': old_bits,
                'BF16_rounding_choice_unchanged': bits == old_bits})
        cases.append({'tokens': case['tokens'], 'proof': proof, 'coordinates': results})
    rows = [row for case in cases for row in case['coordinates']]
    if len(rows) != source['summary']['conditional_FP64_midpoint_ambiguities']:
        raise ValueError('Midpoint audit coverage changed')
    return {'schema': 'e2b_compact_dyadic_floor_resume_20261008_v1',
        'status': 'EXACT_DYADIC_REFERENCE_MIDPOINT_AUDIT_COMPLETED', 'coordinates': len(rows),
        'all_retained_BF16_rounding_choices_unchanged': all(row['BF16_rounding_choice_unchanged'] for row in rows),
        'all_retained_FP64_references_reproduced': all(row['retained_reference64_exactly_reproduced'] for row in rows),
        'cases': cases, 'original_strict_dQ_qualified': False, 'empirically_qualified': False,
        'automatic_promotion': False, 'scope': 'Exact binary BF16 product sums only at the120 preflagged reference midpoints; no new training, GPU arithmetic or original gate change',
        'calibration': {'path': str(calibration), 'sha256': sha(calibration)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--calibration', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'framework_imports': 0})); return
    if not args.output or (not args.self_test and not args.calibration):
        raise ValueError('Declare exclusive output and calibration or self-test')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.sched_setaffinity(0, {40, 41})
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '2'
    began, stop = time.monotonic(), threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic() - began > 110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 2 * 1024**3:
                os._exit(86)
    watcher = threading.Thread(target=guard, daemon=True); watcher.start()
    result = self_test() if args.self_test else audit(args.calibration)
    stop.set(); watcher.join(timeout=1)
    result.update(reader_sha256=sha(__file__), CPU_resources={'affinity': sorted(os.sched_getaffinity(0)),
        'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'RAM_cap_GiB': 2, 'worker_cap_seconds': 110, 'GPU_calls': 0, 'Torch_imports': 0})
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'output': str(args.output), 'status': result.get('status', 'CPU_PROOF_PASS'), 'CPU_resources': result['CPU_resources']}))


if __name__ == '__main__':
    main()
