"""Default-off CPU admission and independent readout of frozen blind dQ exports.

No GPU, framework, training, speed measurement or full reference contraction.
Exact numerator exports are checked, with prespecified tiny input spot checks.
Original strict failures and quality-population limits remain separate.
"""
import argparse
import datetime
import hashlib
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
sys.path.insert(0, str(HERE))


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    require(Path(path).stat().st_size <= 32 << 20, 'JSON exceeds bounded input size')
    return json.loads(Path(path).read_text())


def mapped(path, expected):
    import numpy as np
    with Path(path).open('rb') as stream:
        length = struct.unpack('<Q', stream.read(8))[0]
        require(0 < length <= 1 << 20, 'Unbounded safetensor header')
        header = json.loads(stream.read(length))
    require(set(header) - {'__metadata__'} == set(expected), 'Proof tensor coverage differs')
    arrays, spans = {}, []
    for key, (dtype, shape) in expected.items():
        item = header[key]
        require(item['dtype'] == dtype and item['shape'] == list(shape), 'Proof dtype/shape differs: ' + key)
        start, end = item['data_offsets']
        kind = {'F64': '<f8', 'BF16': '<u2'}[dtype]
        require(0 <= start <= end and end - start == math.prod(shape) * np.dtype(kind).itemsize,
                'Proof byte extent differs')
        spans.append((start, end))
        arrays[key] = np.memmap(path, mode='r', dtype=kind, offset=8 + length + start, shape=shape)
    spans.sort()
    require(spans[0][0] == 0 and all(a[1] == b[0] for a, b in zip(spans, spans[1:])),
            'Proof data has overlapping or missing bytes')
    require(8 + length + spans[-1][1] == Path(path).stat().st_size, 'Proof trailing or missing bytes')
    return arrays


def decode(bits):
    import numpy as np
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32).astype(np.float64)


def selector(input_sha, tokens, excluded):
    excluded = set(excluded)
    ranked = sorted((hashlib.sha256(
        f'{input_sha}:{tokens}:{row}:e2b-compact-dQ-blind-v1'.encode()).hexdigest(), row)
        for row in range(tokens) if row not in excluded)
    return [row for _, row in ranked[:16]]


def receipt_valid(job, launch, receipt):
    require(job['gpus'] == launch['gpus'] == receipt['gpus'] == [2], 'Wrong GPU coverage')
    require(launch['uuids'] == ['GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'], 'Wrong SM89 UUID')
    require(launch['cores'] == [0, 1], 'Actual GPU worker CPU pair differs')
    require(job['cpu_threads'] == job['worker_threads'] == 2 and job['max_ram_gib'] == 4
            and job['max_gpu_memory_mib'] == {'2': 8192} and job['timeout_seconds'] == 180,
            'Original worker resource caps differ')
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed'
            and receipt['timed_out'] is False and not receipt.get('resource_violation'),
            'Blind worker was not cleanly completed')
    require(0 < receipt['wall_seconds'] <= 180, 'Blind worker wall budget failed')
    require(job['performance_claim'] is False and job['training_admitted'] is False
            and job['automatic_promotion'] is False, 'Unexpected promotion scope')


def admit_cpu(plan):
    require(plan.get('CPU_readout_admitted', False), 'CPU readout has no root admission')
    require(sha(__file__) == plan['reader_sha256'], 'Frozen reader source differs')
    for item in plan['pins'].values():
        require(sha(item['path']) == item['sha256'], 'Frozen input differs: ' + item['path'])


def admission(plan):
    directory = Path(plan['job'])
    job, launch, receipt = [read(directory / x) for x in ('job.json', 'launch.json', 'receipt.json')]
    receipt_valid(job, launch, receipt)
    require(sha(directory / 'job.json') == launch['job_sha256'], 'Launched job hash differs')
    manifest = read(plan['pins']['GPU_manifest']['path'])
    require(job == manifest, 'Actual queued job differs from frozen admitted manifest')
    require(job['source_sha256'] == launch['source_sha256'], 'Launched source closure differs')
    checked = []
    for name, digest in job['source_sha256'].items():
        require(sha(directory / 'sources' / digest) == digest, 'Archived source differs: ' + name)
        checked.append({'path': name, 'sha256': digest})
    original = read(plan['pins']['GPU_plan']['path'])
    plan_path = plan['pins']['GPU_plan']['path']
    require(job['source_sha256'][plan_path] == plan['pins']['GPU_plan']['sha256'], 'Executed plan differs')
    require(original['dispatch_admitted'] is True and original['CPU_affinity'] == [0, 1],
            'Worker plan admission/CPU pair differs')
    require(original['source_sha256'].items() <= job['source_sha256'].items(), 'Original source pins missing')
    command = job['command']
    require(command == plan['GPU_command'], 'Original exact operation argv differs')
    actual = [x.replace('{output}', str(directory / 'worker')) for x in command]
    require(actual == launch['command'] == receipt['command'], 'Actual launched argv differs')
    calibration_plan = read(plan['pins']['calibration_plan']['path'])
    for case in original['cases']:
        frozen = next(c for c in calibration_plan['cases'] if c['tokens'] == case['tokens'])
        require(all(case[k] == value for k, value in frozen.items()), 'Frozen case/denominator/selector differs')
        require(case['blind_rows_prespecified'] == selector(case['input_sha256'], case['tokens'], case['calibration_rows']),
                'Prospective selector differs')
        require(set(case['blind_rows_prespecified']).isdisjoint(case['calibration_rows']), 'Blind rows were previously assessed')
    require(original['policy'] == plan['pins']['policy'], 'Risk policy pin differs')
    require(original['resources'] == {'physical_GPU': 2, 'max_GPU_GiB': 8, 'max_CPU_threads': 2,
            'max_RAM_GiB': 4, 'hard_wall_seconds': 180}, 'Original resource policy differs')
    worker = read(directory / 'worker/blind-readout.json')
    require(worker['schema'] == 'e2b_compact_blind_dQ_resume_20261008_v3'
            and worker['status'] == 'BLIND_OPERATION_OUTPUTS_AND_EXACT_DYADIC_REFERENCES_RETAINED',
            'Worker export is incomplete')
    require(worker['plan_sha256'] == plan['pins']['GPU_plan']['sha256']
            and worker['source_sha256'] == original['source_sha256'], 'Runtime source/plan witnesses differ')
    require(worker['automatic_promotion'] is worker['original_strict_dQ_qualified']
            is worker['numerically_qualified_by_this_worker'] is False,
            'Worker unexpectedly promoted a candidate')
    require(worker['training_calls'] == worker['kernel_timing_calls'] == worker['quality_calls'] == 0,
            'Unexpected training/timing/quality work')
    require(0 < worker['elapsed_seconds'] < 175 and worker['CPU_peak_RSS_bytes'] <= 4 * 2**30,
            'Worker resource witness failed')
    require(worker['original_row_and_GQA_receipts_reused_unchanged'] is True, 'Original gates were lost')
    require([c['tokens'] for c in worker['cases']] == [7402, 8166], 'Worker case coverage differs')
    return original, worker, {'job': job, 'launch': launch, 'receipt': receipt,
        'checked_source_archives': checked, 'worker_export_sha256': sha(directory / 'worker/blind-readout.json')}


def exact_exports(records, arrays, rows):
    import numpy as np
    from e2b_compact_dyadic_floor_resume_20261008 import rne_dyadic
    require(records['lattice_binary_exponent'] == -266 and records['blind_rows'] == rows,
            'Exact oracle scope differs')
    require(len(records['exact_numerators']) == 8 * 16 * 256, 'Exact numerator coverage differs')
    seen, integers = set(), {}
    for item in records['exact_numerators']:
        index = (item['head'], item['row_index'], item['feature'])
        require(all(type(x) is int for x in index) and 0 <= index[0] < 8 and 0 <= index[1] < 16
                and 0 <= index[2] < 256 and index not in seen, 'Missing/duplicate exact coordinate')
        require(len(item['signed_hex']) <= 140 and len(item['absolute_hex']) <= 140, 'Unbounded numerator')
        n, s = int(item['signed_hex'], 16), int(item['absolute_hex'], 16)
        require(s >= abs(n) and (s - n) % 2 == 0, 'Impossible signed/absolute-product sum')
        require(arrays['reference64'][index] == math.ldexp(float(n), -266), 'FP64 reference not one rounding of exact export')
        require(arrays['sum_absolute_products64'][index] == math.ldexp(float(s), -266), 'Magnitude reference differs')
        require(int(arrays['correctly_rounded16'][index]) == rne_dyadic(n), 'Exact BF16 RNE differs')
        seen.add(index); integers[index] = (n, s)
    return integers


def assess(reference, magnitude, rounded, actual, rows, global_rms, tokens):
    import numpy as np
    error = np.abs(actual - reference)
    row_rms = np.sqrt(np.mean(reference * reference, axis=2))
    budget = row_rms * .0045 + global_rms * 1e-6
    floor = np.sqrt(np.mean((rounded - reference)**2, axis=2))
    deviation = np.sqrt(np.mean((actual - rounded)**2, axis=2))
    row_error = np.sqrt(np.mean(error**2, axis=2))
    spacing = np.exp2(np.maximum(np.floor(np.log2(np.maximum(np.abs(rounded), 2.**-126))), -126) - 7)
    point = spacing * 1.5 + global_rms * 1e-6
    gamma = tokens * 2.**-24 / (1 - tokens * 2.**-24)
    accumulation = gamma * magnitude
    severe = (magnitude > 0) & (accumulation >= np.abs(reference))
    cap = np.where(severe, budget[:, :, None], point)
    envelope = accumulation + 2.**-8 * (np.abs(reference) + accumulation) + 2.**-134
    flags = {'original_strict_point': error > point, 'ordinary_point': (~severe) & (error > point),
        'severe_point': severe & (error > budget[:, :, None]), 'conditional_envelope': error > envelope}
    row_flags = {'original_row': row_error > budget, 'floor_allocated_row': floor + deviation > budget,
                 'floor_exceeds_unchanged_row_budget': floor > budget}
    def coordinates(mask):
        return [[int(h), rows[int(r)], int(d)] for h, r, d in np.argwhere(mask)]
    def row_coordinates(mask):
        return [[int(h), rows[int(r)]] for h, r in np.argwhere(mask)]
    def percentiles(x):
        return dict(zip(('p50', 'p90', 'p99', 'p99.9', 'max'), np.quantile(x, [.5, .9, .99, .999, 1.]).tolist()))
    result = {'elements': int(reference.size), 'fixed_original_global_RMS': global_rms,
        'severe_coordinates': int(severe.sum()),
        **{name + '_violations': coordinates(mask) for name, mask in flags.items()},
        **{name + '_violations': row_coordinates(mask) for name, mask in row_flags.items()},
        'prospective_blind_policy_pass': not any(np.any(x) for x in
            [flags['ordinary_point'], flags['severe_point'], flags['conditional_envelope'], *row_flags.values()]),
        'floor_plus_deviation_over_row_budget': percentiles((floor + deviation) / budget),
        'absolute_error': percentiles(error), 'error_in_BF16_ULP': percentiles(error / spacing),
        'minimum_row_budget_remaining': float(np.min(budget - floor - deviation)),
        'error_over_new_point_cap': percentiles(error / cap),
        'error_over_conditional_envelope': percentiles(error / envelope),
        'F_row': percentiles(floor), 'D_row': percentiles(deviation),
        'every_row': [{'head': h, 'query_row': rows[r], 'reference_RMS': float(row_rms[h, r]),
            'unchanged_budget': float(budget[h, r]), 'F': float(floor[h, r]), 'D': float(deviation[h, r]),
            'actual_RMSE': float(row_error[h, r]), 'remaining': float(budget[h, r] - floor[h, r] - deviation[h, r])}
            for h in range(8) for r in range(len(rows))]}
    auxiliary = {'error': error, 'severe': severe, 'cap': cap, 'spacing': spacing,
                 'envelope': envelope, 'floor_absolute': np.abs(rounded - reference)}
    worst = np.argsort((error / cap).ravel(), kind='stable')[-32:][::-1]
    result['worst32_by_new_cap_ratio'] = [{'coordinate': [int(h), rows[int(r)], int(d)],
        'reference': float(reference[h, r, d]), 'rounded_BF16': float(rounded[h, r, d]),
        'actual': float(actual[h, r, d]), 'absolute_error': float(error[h, r, d]),
        'cap': float(cap[h, r, d]), 'ratio': float(error[h, r, d] / cap[h, r, d]),
        'severe': bool(severe[h, r, d]), 'sum_absolute_products': float(magnitude[h, r, d])}
        for h, r, d in (np.unravel_index(int(i), reference.shape) for i in worst)]
    return result, auxiliary


def compare_worker(actual, declared):
    aliases = {'floor_exceeds_unchanged_row_budget': 'floor_exceeds_unchanged_row_budget_violations'}
    for key, value in declared.items():
        target = aliases.get(key, key)
        require(target in actual, 'Worker metric is not independently recomputed: ' + key)
        other = actual[target]
        if isinstance(value, dict):
            require(all(math.isclose(value[k], other[k], rel_tol=1e-12, abs_tol=1e-30) for k in value),
                    'Worker numeric distribution differs: ' + key)
        elif isinstance(value, float):
            require(math.isclose(value, other, rel_tol=1e-12, abs_tol=1e-30), 'Worker scalar differs: ' + key)
        else:
            require(value == other, 'Worker gate/coverage differs: ' + key)


def decision(calibration_pass, midpoint_pass, blind_pass):
    passed = calibration_pass and midpoint_pass and blind_pass
    return {'status': 'EMPIRICALLY_QUALIFIED_UNDER_DECLARED_CANCELLATION_POLICY' if passed
                     else 'EMPIRICAL_CANCELLATION_POLICY_NOT_QUALIFIED',
        'limited_empirical_operation_qualification': passed, 'original_strict_dQ_qualified': False,
        'automatic_promotion': False, 'universal_hardware_error_bound_proven': False,
        'whole_training_quality_qualified_by_this_reader': False}


def analyze(plan):
    import numpy as np
    from e2b_compact_dyadic_floor_resume_20261008 import exact_product_columns
    original, worker, receipt = admission(plan)
    calibration = read(plan['pins']['calibration_result']['path'])
    midpoint = read(plan['pins']['midpoint_result']['path'])
    require(calibration['original_strict_dQ_qualified'] is calibration['empirically_qualified'] is False,
            'Original strict or calibration-only flag changed')
    require(midpoint['coordinates'] == 120 and midpoint['all_retained_FP64_references_reproduced']
            and midpoint['all_retained_BF16_rounding_choices_unchanged'], 'Midpoint audit incomplete')
    cases, all_pass = [], True
    for case, observed in zip(original['cases'], worker['cases']):
        tokens, rows = case['tokens'], case['blind_rows_prespecified']
        require(observed['blind_rows'] == rows and observed['labeled_regression_rows'] == case['labeled_regression_rows'],
                'Runtime rows differ')
        require(observed['full_T_represented_terms'] == tokens
            and observed['calibration_coefficient_rows_and_full_operand_bytes_unchanged'] is True
            and observed['blind_and_regression_compact_dS_fullT_row_bytes_equal_native'] is True,
            'Represented-input/compact-row witnesses missing')
        require(observed['peak_GPU_allocated_bytes'] <= 8 * 2**30, 'GPU peak exceeds admitted cap')
        proof_path = Path(plan['job']) / 'worker' / f'T{tokens}-blind-dQ-proof.safetensors'
        exact_path = Path(plan['job']) / 'worker' / f'T{tokens}-blind-exact-dyadic.json'
        require(observed['proof']['path'] == str(proof_path) and sha(proof_path) == observed['proof']['sha256'],
                'Output proof path/hash differs')
        require(observed['exact_reference']['path'] == str(exact_path)
                and sha(exact_path) == observed['exact_reference']['sha256']
                and observed['exact_reference']['only_blind_rows_recomputed'] is True, 'Exact oracle export differs')
        count = 16 + len(case['labeled_regression_rows'])
        expected = {key: ('F64', (8, count, 256)) for key in ('reference64', 'sum_absolute_products64')}
        expected.update({key: ('BF16', (8, count, 256)) for key in ('correctly_rounded16', 'native16', 'candidate16')})
        expected.update(matrix16_selected=('BF16', (8, count, tokens)), operand16=('BF16', (8, tokens, 256)))
        arrays = mapped(proof_path, expected)
        integers = exact_exports(read(exact_path), arrays, rows)
        require(all(np.isfinite(decode(arrays[k])).all() for k in
                    ('correctly_rounded16', 'native16', 'candidate16', 'matrix16_selected', 'operand16')),
                'Nonfinite represented tensor')
        require(np.isfinite(arrays['reference64']).all() and np.isfinite(arrays['sum_absolute_products64']).all(),
                'Nonfinite reference')
        old_shape = (8, len(case['calibration_rows']), 256)
        old_expected = {key: ('F64', old_shape) for key in ('reference64', 'sum_absolute_products64')}
        old_expected.update({key: ('BF16', old_shape) for key in ('native16', 'candidate16')})
        old_expected.update(matrix16_selected=('BF16', (8, len(case['calibration_rows']), tokens)),
                            operand16=('BF16', (8, tokens, 256)))
        old = mapped(case['proof']['path'], old_expected)
        require(np.array_equal(arrays['operand16'], old['operand16']), 'Full original key operand differs')
        for index, row in enumerate(rows + case['labeled_regression_rows']):
            columns = np.arange(tokens)
            require(not np.any(arrays['matrix16_selected'][:, index, (columns > row) | (row - columns >= 512)] & 0x7fff),
                    'Selected dS row escaped causal512')
        if count == 17:
            old_index = case['calibration_rows'].index(500)
            for key in ('reference64', 'sum_absolute_products64', 'matrix16_selected'):
                require(np.array_equal(arrays[key][:, 16], old[key][:, old_index]), 'Reused regression reference/coefficients differ')
        # Four fixed coordinates total, rather than recomputing all32 new rows.
        spotchecks = []
        for head, index, feature in plan['reference_spot_checks']:
            exact = exact_product_columns(arrays['matrix16_selected'][head, index],
                                           arrays['operand16'][head, :, feature:feature+1])
            require(integers[head, index, feature] == (exact['signed_numerators'][0],
                    exact['absolute_product_numerators'][0]), 'Prespecified allT numerator input spotcheck failed')
            spotchecks.append([head, rows[index], feature])
        ref, mag = arrays['reference64'][:, :16], arrays['sum_absolute_products64'][:, :16]
        rounded = decode(arrays['correctly_rounded16'][:, :16])
        arms, aux = {}, {}
        for arm in ('native', 'candidate'):
            arms[arm], aux[arm] = assess(ref, mag, rounded, decode(arrays[arm+'16'][:, :16]),
                                        rows, case['original_assessed_global_RMS'], tokens)
            compare_worker(arms[arm], observed['blind_metrics'][arm])
            all_pass &= arms[arm]['prospective_blind_policy_pass']
        regression = {}
        if count == 17:
            for arm in ('native', 'candidate'):
                regression[arm], _ = assess(arrays['reference64'][:, 16:], arrays['sum_absolute_products64'][:, 16:],
                    decode(arrays['correctly_rounded16'][:, 16:]), decode(arrays[arm+'16'][:, 16:]),
                    [500], case['original_assessed_global_RMS'], tokens)
                compare_worker(regression[arm], observed['regression_metrics'][arm])
                all_pass &= regression[arm]['prospective_blind_policy_pass']
        errors = []
        for h in range(8):
            for r in range(16):
                for d in range(256):
                    errors.append([h, rows[r], d, float(ref[h,r,d]), float(mag[h,r,d]), float(rounded[h,r,d]),
                        bool(aux['native']['severe'][h,r,d]), float(aux['native']['cap'][h,r,d]),
                        float(aux['native']['floor_absolute'][h,r,d]),
                        float(aux['native']['error'][h,r,d]), float(aux['candidate']['error'][h,r,d])])
        cases.append({'tokens': tokens, 'blind_rows': rows, 'labeled_regression_rows': case['labeled_regression_rows'],
            'proof': observed['proof'], 'exact_reference': observed['exact_reference'],
            'all32768_exact_numerator_Q_reference_and_magnitude_exports_validated': True,
            'full_original_key_operand_bytes_match': True, 'prespecified_input_spot_checks': spotchecks,
            'blind_metrics': arms, 'regression_metrics': regression,
            'every_blind_coordinate_error': {'columns': ['head','query_row','feature','reference64','sum_absolute_products64',
                'correct_BF16','severe','new_point_cap','BF16_floor_absolute','native_absolute_error','candidate_absolute_error'],
                'rows': errors}})
    quality = read(plan['pins']['quality_result']['path'])
    return {**decision(calibration['summary']['calibration_policy_all_pass'], True, all_pass),
        'schema': 'e2b_compact_blind_dQ_cpu_readout_resume_20261008_v1',
        'admission': receipt, 'summary': {'blind_rows': 32, 'unique_blind_coordinates': 65536,
            'native_plus_candidate_blind_coordinates': 131072, 'independent_fullT_input_spot_checks': 4,
            'all_worker_metrics_independently_reproduced': True, 'blind_and_regression_policy_all_pass': all_pass},
        'cases': cases, 'original_strict_failures': calibration['original_strict_failures'],
        'original_strict_gates': calibration['original_strict_gates'],
        'original_row_and_GQA_verdicts_unchanged': True,
        'calibration_and_midpoint_evidence': {k: plan['pins'][k] for k in
                ('calibration_result', 'midpoint_result', 'policy')},
        'quality_evidence': {'pin': plan['pins']['quality_result'], 'retained_status': quality.get('status'),
            'scope': 'Previously supported saved-adapter fresh22 and expanded66 teacher-forced NLL only; original44 upper95 exceeds0.01 and remains inconclusive. One seed, six updates, curated cohorts; no convergence or repair-quality claim.'},
        'limits': ['Limited frozen SM89 causal512 head256 represented-BF16 dQ operating-domain confirmation only.',
            'Original strict dQ qualification remains false, and all original dK/dV/GQA gates remain unchanged.',
            'Conditional gamma_fullT is an input-only cancellation classifier and veto diagnostic, not a proven TensorCore IEEE accumulation bound.',
            'Exact exported numerators/RNE/FP64 references are checked for every blind coordinate; their connection to input products is supplied by pinned executed oracle/source, its independent tiny CPU proof, and four prespecified allT input spotchecks. No full32-row reference contraction is repeated.',
            'Calibration samples are not blind confirmation; original retained-control contractions and training/quality/performance jobs were not repeated.',
            'This reader never selects a best training configuration or establishes physics-limit completion.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'framework_imports': 0, 'GPU_calls': 0,
                          'automatic_promotion': False})); return
    require(args.plan and args.output, 'Declare plan and exclusive output')
    plan = read(args.plan)
    admit_cpu(plan)  # Root gate before blind errors or tensor payloads are opened.
    require(set(os.sched_getaffinity(0)) <= {36,37}, 'CPU partition differs')
    resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU wall cap')))
    signal.alarm(110)
    result = analyze(plan)
    result.update(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        reader_sha256=sha(__file__), plan_sha256=sha(args.plan),
        CPU_resources={'affinity': sorted(os.sched_getaffinity(0)), 'max_RAM_GiB': 2,
            'wall_cap_seconds': 110, 'elapsed_seconds': time.monotonic()-began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'GPU_calls': 0, 'framework_imports': any(x in sys.modules for x in ('torch','jax','tensorflow'))})
    require(not result['CPU_resources']['framework_imports'], 'Framework imported')
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    require(time.monotonic()-began < 110, 'CPU readout wall exceeded')
    print(json.dumps({'output':str(args.output),'sha256':sha(args.output),'status':result['status'],
                      'summary':result['summary'],'CPU_resources':result['CPU_resources']},indent=2))


if __name__ == '__main__':
    main()
