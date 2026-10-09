"""Default-off CPU calibration of a separately frozen cancellation-risk policy.

Stored FP64 references are reused; no contraction, GPU or training is executed.
Calibration cannot qualify the required blind test or promote a configuration.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import time


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def decode(bits):
    import numpy as np
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32).astype(np.float64)


def direct_rne(values):
    """Round binary64 directly to BF16, including ties, subnormals and overflow."""
    import numpy as np
    values = np.asarray(values, dtype=np.float64)
    absolute = np.abs(values)
    result = np.zeros(values.shape, dtype=np.uint16)
    finite = np.isfinite(absolute)
    subnormal = finite & (absolute < 2.**-126)
    result[subnormal] = np.rint(np.ldexp(absolute[subnormal], 133)).astype(np.uint16)
    normal = finite & ~subnormal
    _, exponents = np.frexp(absolute[normal])
    exponents = exponents.astype(np.int64) - 1
    codes = np.full(exponents.shape, 0x7f80, dtype=np.uint16)
    representable = exponents <= 127
    rounded = np.rint(np.ldexp(absolute[normal][representable],
                              7 - exponents[representable])).astype(np.int64)
    codes[representable] = (((exponents[representable] + 127) << 7)
                            + rounded - 128).astype(np.uint16)
    result[normal] = codes
    result[np.isinf(absolute)] = 0x7f80
    result[np.isnan(absolute)] = 0x7fc0
    return result | (np.signbit(values).astype(np.uint16) << 15)


def self_test():
    import numpy as np
    tie = 1. + 2.**-8
    tests = [
        ('positive_zero', 0., 0x0000), ('negative_zero', -0., 0x8000),
        ('even_lower_tie', tie, 0x3f80),
        ('even_upper_tie', 1. + 3 * 2.**-8, 0x3f82),
        ('above_tie', np.nextafter(tie, np.inf), 0x3f81),
        ('below_tie', np.nextafter(tie, -np.inf), 0x3f80),
        ('negative_above_tie', -np.nextafter(tie, np.inf), 0xbf81),
        ('smallest_subnormal', 2.**-133, 0x0001),
        ('subnormal_even_zero_tie', 2.**-134, 0x0000),
        ('subnormal_above_zero_tie', np.nextafter(2.**-134, np.inf), 0x0001),
        ('subnormal_even_upper_tie', 3 * 2.**-134, 0x0002),
        ('smallest_normal', 2.**-126, 0x0080),
        ('normal_subnormal_tie', 2.**-126 - 2.**-134, 0x0080),
        ('negative_subnormal', -2.**-133, 0x8001),
        ('largest_finite', (2 - 2.**-7) * 2.**127, 0x7f7f),
        ('overflow_tie', (2 - 2.**-8) * 2.**127, 0x7f80),
        ('below_overflow_tie', np.nextafter((2 - 2.**-8) * 2.**127, 0), 0x7f7f),
        ('binary64_min_subnormal', np.nextafter(0., 1.), 0),
        ('binary64_max', np.finfo(np.float64).max, 0x7f80),
        ('positive_infinity', np.inf, 0x7f80),
        ('negative_infinity', -np.inf, 0xff80), ('quiet_nan', np.nan, 0x7fc0)]
    for name, value, expected in tests:
        assert int(direct_rne(value)) == expected, name
    trapped = np.nextafter(tie, np.inf)
    assert int(direct_rne(trapped)) == 0x3f81
    assert int(direct_rne(np.float64(np.float32(trapped)))) == 0x3f80
    # Every finite BF16 number is a fixed point, including signed zero.
    all_bits = np.arange(65536, dtype=np.uint16)
    finite = (all_bits & 0x7f80) != 0x7f80
    assert np.array_equal(direct_rne(decode(all_bits[finite])), all_bits[finite])
    assert int(direct_rne(-6.936605512208871e-9)) == 0xb1ee
    # A new policy pass must never erase an original strict failure.
    assert status(True, True)['original_strict_dQ_qualified'] is False
    assert status(True, True)['empirically_qualified'] is False
    assert status(True, False)['status'] == 'CALIBRATION_POLICY_FAILURE'
    return {'passed': True, 'named_edge_cases': [name for name, _, _ in tests],
            'all_finite_BF16_fixed_points': int(finite.sum()),
            'FP64_to_FP32_double_rounding_trap_reproduced': True,
            'old_strict_failure_and_no_blind_qualification_preserved': True}


def status(old_failure, calibration_pass):
    if not old_failure:
        raise ValueError('Frozen original strict failure was lost')
    return {'status': 'CALIBRATION_ONLY_BLIND_CONFIRMATION_REQUIRED' if calibration_pass
                     else 'CALIBRATION_POLICY_FAILURE',
            'original_strict_dQ_qualified': False, 'empirically_qualified': False,
            'automatic_promotion': False, 'training_quality_qualified_by_this_reader': False}


def mapped(path):
    import numpy as np
    with Path(path).open('rb') as stream:
        length = struct.unpack('<Q', stream.read(8))[0]
        if length > 1 << 20:
            raise ValueError('Oversized safetensor header')
        header = json.loads(stream.read(length))
    output = {}
    for key in ('reference64', 'sum_absolute_products64', 'native16', 'candidate16'):
        item = header[key]
        dtype = {'F64': '<f8', 'BF16': '<u2'}[item['dtype']]
        start, stop = item['data_offsets']
        if stop - start != int(np.prod(item['shape'])) * np.dtype(dtype).itemsize:
            raise ValueError('Tensor byte extent differs from shape')
        output[key] = np.memmap(path, mode='r', dtype=dtype,
                               offset=8 + length + start, shape=tuple(item['shape']))
    return output


def quantiles(values):
    import numpy as np
    return dict(zip(('p50', 'p90', 'p99', 'p99.9', 'max'),
                    np.quantile(values, [.5, .9, .99, .999, 1.]).tolist()))


def positions(mask, rows):
    import numpy as np
    return [[int(h), rows[int(r)], int(d)] for h, r, d in np.argwhere(mask)]


def rows_at(mask, rows):
    import numpy as np
    return [[int(h), rows[int(r)]] for h, r in np.argwhere(mask)]


def calibrate(plan):
    import numpy as np
    component = json.loads(Path(plan['component']['path']).read_text())
    cases = []
    original_gates = []
    for case in component['cases']:
        for operation in case['operations']:
            for arm in ('native', 'candidate'):
                for name, receipt in [('per_head', operation['sampled_FP64_accuracy'][arm]),
                                      *operation['GQA_accuracy'].get(arm, {}).items()]:
                    original_gates.append({'tokens': case['tokens'], 'operation': operation['operation'],
                        'arm': arm, 'gate': name, 'passed': receipt['passes_prespecified_component_budget'],
                        'elementwise_violations': receipt['elementwise_violations'],
                        'row_violation_coordinates': receipt['row_violation_coordinates']})
        operation = next(x for x in case['operations'] if x['operation'] == 'dQ')
        frozen = next(x for x in plan['cases'] if x['tokens'] == case['tokens'])
        assert operation['rows'] == frozen['calibration_rows']
        assert operation['proof'] == frozen['proof']['path']
        assert operation['proof_sha256'] == frozen['proof']['sha256']
        assert sha(operation['proof']) == operation['proof_sha256']
        data = mapped(operation['proof'])
        reference = np.asarray(data['reference64'])
        magnitude = np.asarray(data['sum_absolute_products64'])
        assert reference.shape == magnitude.shape == (8, len(operation['rows']), 256)
        assert np.isfinite(reference).all() and np.isfinite(magnitude).all()
        assert np.all(magnitude >= np.abs(reference))
        qbits = direct_rne(reference)
        rounded = decode(qbits)
        assert np.isfinite(rounded).all()
        rms = frozen['original_assessed_global_RMS']
        assert all(x['reference_global_rms_assessed_entries'] == rms
                   for x in operation['sampled_FP64_accuracy'].values())
        row_rms = np.sqrt(np.mean(reference**2, axis=-1))
        budget = .0045 * row_rms + 1e-6 * rms
        floor = np.sqrt(np.mean((rounded - reference)**2, axis=-1))
        gamma = case['tokens'] * 2.**-24 / (1 - case['tokens'] * 2.**-24)
        h32 = gamma * magnitude
        severe = (magnitude > 0) & (h32 >= np.abs(reference))
        spacing = np.exp2(np.maximum(np.floor(np.log2(np.maximum(np.abs(rounded), 2.**-126))), -126) - 7)
        old_limit = 1.5 * spacing + 1e-6 * rms
        new_limit = np.where(severe, budget[..., None], old_limit)
        envelope = h32 + 2.**-8 * (np.abs(reference) + h32) + 2.**-134
        # Reference uncertainty is diagnostic, conditional on a standard FP64
        # rounding model. It is not an assertion about the stored vendor order.
        g64 = case['tokens'] * 2.**-53 / (1 - case['tokens'] * 2.**-53)
        qabs = qbits & 0x7fff
        previous = decode(np.maximum(qabs.astype(np.int32) - 1, 0).astype(np.uint16))
        following = decode((qabs + 1).astype(np.uint16))
        lower_mid = (np.abs(rounded) + previous) / 2
        upper_mid = (np.abs(rounded) + following) / 2
        distance = np.minimum(np.abs(np.abs(reference) - lower_mid),
                              np.abs(np.abs(reference) - upper_mid))
        ambiguous = (magnitude > 0) & (distance <= g64 * magnitude)
        arms = {}
        for arm in ('native', 'candidate'):
            actual = decode(data[arm + '16'])
            assert actual.shape == reference.shape and np.isfinite(actual).all()
            error = np.abs(actual - reference)
            deviation = np.sqrt(np.mean((actual - rounded)**2, axis=-1))
            row_error = np.sqrt(np.mean(error**2, axis=-1))
            old_point_bad = error > old_limit
            old_row_bad = row_error > budget
            old = operation['sampled_FP64_accuracy'][arm]
            assert positions(old_point_bad, operation['rows']) == [x['index'] for x in old['elementwise_violations']]
            assert rows_at(old_row_bad, operation['rows']) == old['row_violation_coordinates']
            for item in old['per_head_row']:
                index = (item['head'], operation['rows'].index(item['query_row']))
                assert np.isclose(row_rms[index], item['reference_rms'], rtol=1e-12, atol=0)
                assert np.isclose(budget[index], item['limit'], rtol=1e-12, atol=0)
            ordinary_bad = ~severe & old_point_bad
            severe_bad = severe & (error > budget[..., None])
            floor_bad = floor + deviation > budget
            envelope_bad = error > envelope
            arms[arm] = {
                'elements': int(reference.size), 'head_rows': int(row_rms.size),
                'original_strict_pass': old['passes_prespecified_component_budget'],
                'original_point_violations': positions(old_point_bad, operation['rows']),
                'original_row_violations': rows_at(old_row_bad, operation['rows']),
                'ordinary_point_violations': positions(ordinary_bad, operation['rows']),
                'severe_point_violations': positions(severe_bad, operation['rows']),
                'floor_allocated_row_violations': rows_at(floor_bad, operation['rows']),
                'conditional_envelope_violations': positions(envelope_bad, operation['rows']),
                'calibration_policy_pass': not any(np.any(x) for x in
                    (ordinary_bad, severe_bad, floor_bad, old_row_bad, envelope_bad)),
                'error_over_new_point_cap': quantiles(error / new_limit),
                'absolute_error': quantiles(error),
                'error_in_BF16_ULP': quantiles(error / spacing),
                'error_over_conditional_envelope': quantiles(error / envelope),
                'floor_F_row': quantiles(floor), 'deviation_D_row': quantiles(deviation),
                'floor_plus_deviation_over_unchanged_row_budget': quantiles((floor + deviation) / budget),
                'minimum_row_budget_remaining': float(np.min(budget - floor - deviation)),
                'every_row': [{'head': h, 'query_row': operation['rows'][r],
                    'reference_RMS': float(row_rms[h, r]), 'unchanged_budget': float(budget[h, r]),
                    'F': float(floor[h, r]), 'D': float(deviation[h, r]),
                    'actual_row_RMSE': float(row_error[h, r]),
                    'remaining': float(budget[h, r] - floor[h, r] - deviation[h, r])}
                    for h in range(8) for r in range(len(operation['rows']))]}
        native_error = np.abs(decode(data['native16']) - reference)
        candidate_error = np.abs(decode(data['candidate16']) - reference)
        cases.append({'tokens': case['tokens'], 'proof': frozen['proof'],
            'calibration_rows': operation['rows'], 'direct_RNE_output_shape': list(qbits.shape),
            'original_assessed_global_RMS_fixed': rms,
            'severe_coordinate_count': int(severe.sum()),
            'exact_zero_reference_count': int(np.count_nonzero(reference == 0)),
            'exact_zero_nonzero_sum_absolute_products': int(np.count_nonzero((reference == 0) & (magnitude > 0))),
            'nonzero_subnormal_correctly_rounded_count': int(np.count_nonzero((qabs > 0) & (qabs < 128))),
            'conditional_FP64_midpoint_ambiguity_count': int(ambiguous.sum()),
            'conditional_FP64_midpoint_ambiguities': positions(ambiguous, operation['rows']),
            'floor_exceeds_row_budget': rows_at(floor > budget, operation['rows']),
            'paired_candidate_minus_native_absolute_error': quantiles(candidate_error - native_error),
            'arms': arms})
    failed = [x for x in original_gates if not x['passed']]
    assert len(original_gates) == 28 and len(failed) == 2
    assert all(x['tokens'] == 8166 and x['operation'] == 'dQ' for x in failed)
    assert all(x['passed'] for x in original_gates if x['gate'] != 'per_head')
    passed = all(a['calibration_policy_pass'] for c in cases for a in c['arms'].values())
    return {**status(True, passed), 'calibration_only': True,
        'direct_RNE_floor_relative_to_retained_FP64': True,
        'exact_real_dot_floor_universally_certified': False,
        'reference_limit': 'Existing independent fullT fsum audit certifies the known failing coordinate. Other retained FP64 references are reused unchanged. Conditional FP64 midpoint diagnostics do not prove vendor arithmetic or partial-sum rounding; exact midpoint fallback belongs to the new blind confirmation.',
        'original_strict_gates': original_gates, 'original_strict_failures': failed,
        'original_row_and_GQA_verdicts_unchanged': True, 'all_original_GQA_gates_pass': True,
        'summary': {'native_plus_candidate_coordinates': sum(a['elements'] for c in cases for a in c['arms'].values()),
            'unique_dQ_head_rows': sum(len(c['calibration_rows']) * 8 for c in cases),
            'calibration_policy_all_pass': passed,
            'conditional_FP64_midpoint_ambiguities': sum(c['conditional_FP64_midpoint_ambiguity_count'] for c in cases)},
        'cases': cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if not args.run and not args.self_test:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0,
                          'framework_imports': 0, 'automatic_promotion': False}))
        return
    began = time.monotonic()
    if not set(os.sched_getaffinity(0)) <= {36, 37}:
        raise ValueError('CPU affinity exceeds the declared partition')
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU wall cap')))
    signal.alarm(110)
    if args.self_test:
        print(json.dumps(self_test(), allow_nan=False))
        return
    plan = json.loads(args.plan.read_text())
    if not plan['CPU_readout_admitted']:
        raise ValueError('CPU calibration plan is not admitted')
    if sha(__file__) != plan['reader_sha256']:
        raise ValueError('Reader source differs from frozen plan')
    for item in (plan['policy'], plan['component'], plan['original_conditional_diagnostic']):
        if sha(item['path']) != item['sha256']:
            raise ValueError('Frozen input differs: ' + item['path'])
    report = calibrate(plan)
    report.update(schema='e2b_compact_empirical_numerical_resume_20261008_result_v1',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        plan={'path': str(args.plan.resolve()), 'sha256': sha(args.plan)},
        reader={'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)},
        CPU_resources={'affinity': sorted(os.sched_getaffinity(0)), 'max_RAM_GiB': 2,
            'wall_cap_seconds': 110, 'elapsed_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'GPU_calls': 0, 'new_contractions': 0,
            'framework_imports': any(x in sys.modules for x in ('torch', 'jax', 'tensorflow'))})
    assert not report['CPU_resources']['framework_imports']
    assert report['CPU_resources']['elapsed_seconds'] < 110
    with args.output.open('x') as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'result': str(args.output), 'sha256': sha(args.output),
        'status': report['status'], 'summary': report['summary'],
        'CPU_resources': report['CPU_resources']}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
