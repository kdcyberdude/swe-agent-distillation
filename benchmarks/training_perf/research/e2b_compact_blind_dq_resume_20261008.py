"""Default-off blind dQ confirmation; frozen binaries, exact dyadic references.

This operation diagnostic does not time kernels, train, score quality or promote.
Only the prespecified new rows obtain new reference contractions. Row500 is a
labeled regression and reuses its stored reference after full operand checks.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_rows(input_sha, tokens, excluded):
    return [row for _, row in sorted(
        (hashlib.sha256(f'{input_sha}:{tokens}:{row}:e2b-compact-dQ-blind-v1'.encode()).hexdigest(), row)
        for row in range(tokens) if row not in set(excluded))[:16]]


def dyadic_bits(numerator):
    """Exact BF16 RNE of signed integer times2^-266, with no float intermediary."""
    sign = 0x8000 if numerator < 0 else 0
    value = abs(numerator)
    if value == 0:
        return sign
    exponent = value.bit_length() - 1 - 266
    if exponent > 127:
        return sign | 0x7f80
    shift = max(133, value.bit_length() - 8)
    quotient, remainder = divmod(value, 1 << shift)
    midpoint = 1 << (shift - 1)
    quotient += remainder > midpoint or (remainder == midpoint and quotient & 1)
    code = quotient if exponent < -126 else ((exponent + 127) << 7) + quotient - 128
    return sign | code


def factors(bits):
    import numpy as np
    bits = np.asarray(bits, dtype=np.uint16)
    exponent = ((bits >> 7) & 255).astype(np.int32)
    if np.any(exponent == 255):
        raise ValueError('Exact dyadic reference requires finite BF16 inputs')
    significand = (bits & 127).astype(np.int64) + np.where(exponent > 0, 128, 0)
    significand *= np.where(bits & 0x8000, -1, 1)
    return significand, np.maximum(exponent - 1, 0)


def exact_rows(matrix_bits, operand_bits):
    """All originalT terms; exact int64 exponent buckets then Python integers.

    BF16 x = signed_significand *2^(shift-133). A product bucket has at most
    T*255^2 magnitude, below2^31 for admittedT, so every int64 partial sum is
    exact. Zero coefficients are skipped exactly, including padded support.
    """
    import numpy as np
    shape = matrix_bits.shape[:2] + (256,)
    reference, magnitude = np.empty(shape, np.float64), np.empty(shape, np.float64)
    rounded = np.empty(shape, np.uint16)
    numerators = []
    for head in range(8):
        operand_m, operand_e = factors(operand_bits[head])
        for row in range(matrix_bits.shape[1]):
            coefficient_m, coefficient_e = factors(matrix_bits[head, row])
            active = np.flatnonzero(coefficient_m)
            product = coefficient_m[active, None] * operand_m[active]
            exponents = coefficient_e[active, None] + operand_e[active]
            signed = np.zeros((507, 256), dtype=np.int64)
            absolute = np.zeros_like(signed)
            dimensions = np.broadcast_to(np.arange(256), product.shape)
            np.add.at(signed, (exponents, dimensions), product)
            np.add.at(absolute, (exponents, dimensions), np.abs(product))
            for feature in range(256):
                n = sum(int(signed[e, feature]) << int(e)
                        for e in np.flatnonzero(signed[:, feature]))
                s = sum(int(absolute[e, feature]) << int(e)
                        for e in np.flatnonzero(absolute[:, feature]))
                reference[head, row, feature] = math.ldexp(float(n), -266)
                magnitude[head, row, feature] = math.ldexp(float(s), -266)
                rounded[head, row, feature] = dyadic_bits(n)
                numerators.append({'head': head, 'row_index': row, 'feature': feature,
                                   'signed_hex': hex(n), 'absolute_hex': hex(s)})
    return reference, magnitude, rounded, numerators


def metrics(reference, magnitude, qbits, actual_bits, rows, global_rms, tokens):
    import numpy as np
    from e2b_compact_empirical_numerical_resume_20261008 import decode, positions, rows_at, quantiles
    actual, rounded = decode(actual_bits), decode(qbits)
    if not all(np.isfinite(x).all() for x in (reference, magnitude, actual, rounded)):
        raise ValueError('Nonfinite blind proof')
    error = np.abs(actual - reference)
    row_rms = np.sqrt(np.mean(reference**2, axis=-1))
    budget = .0045 * row_rms + 1e-6 * global_rms
    floor = np.sqrt(np.mean((rounded - reference)**2, axis=-1))
    deviation = np.sqrt(np.mean((actual - rounded)**2, axis=-1))
    row_error = np.sqrt(np.mean(error**2, axis=-1))
    spacing = np.exp2(np.maximum(np.floor(np.log2(np.maximum(np.abs(rounded), 2.**-126))), -126) - 7)
    original_point = error > 1.5 * spacing + 1e-6 * global_rms
    gamma = tokens * 2.**-24 / (1 - tokens * 2.**-24)
    h32 = gamma * magnitude
    severe = (magnitude > 0) & (h32 >= np.abs(reference))
    ordinary_bad = ~severe & original_point
    severe_bad = severe & (error > budget[..., None])
    floor_bad = floor + deviation > budget
    row_bad = row_error > budget
    envelope = h32 + 2.**-8 * (np.abs(reference) + h32) + 2.**-134
    envelope_bad = error > envelope
    return {'elements': int(reference.size), 'fixed_original_global_RMS': global_rms,
        'severe_coordinates': int(severe.sum()),
        'original_strict_point_violations': positions(original_point, rows),
        'original_row_violations': rows_at(row_bad, rows),
        'ordinary_point_violations': positions(ordinary_bad, rows),
        'severe_point_violations': positions(severe_bad, rows),
        'floor_allocated_row_violations': rows_at(floor_bad, rows),
        'floor_exceeds_unchanged_row_budget': rows_at(floor > budget, rows),
        'conditional_envelope_violations': positions(envelope_bad, rows),
        'prospective_blind_policy_pass': not any(np.any(x) for x in
            (ordinary_bad, severe_bad, floor_bad, row_bad, envelope_bad)),
        'floor_plus_deviation_over_row_budget': quantiles((floor + deviation) / budget),
        'absolute_error': quantiles(error), 'error_in_BF16_ULP': quantiles(error / spacing),
        'minimum_row_budget_remaining': float(np.min(budget - floor - deviation))}


def admitted(plan):
    if not plan.get('dispatch_admitted', False):
        raise ValueError('Blind dQ preparation has no GPU dispatch admission')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != plan['uuid']:
        raise ValueError('Exactly the admitted GPU UUID must be visible')
    if not set(os.sched_getaffinity(0)) <= set(plan['CPU_affinity']):
        raise ValueError('CPU affinity exceeds admitted pair')
    if plan['resources'] != {'physical_GPU': 2, 'max_GPU_GiB': 8, 'max_CPU_threads': 2,
                             'max_RAM_GiB': 4, 'hard_wall_seconds': 180}:
        raise ValueError('Blind resource contract differs')
    for case in plan['cases']:
        rows = select_rows(case['input_sha256'], case['tokens'], case['calibration_rows'])
        if rows != case['blind_rows_prespecified'] or len(set(rows)) != 16:
            raise ValueError('Prespecified blind row selector differs')
        if set(rows) & set(case['calibration_rows']):
            raise ValueError('Blind rows were already assessed')
    for path, expected in plan['source_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Pinned source/input changed: ' + path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0,
                          'framework_imports': 0, 'automatic_promotion': False}))
        return
    admitted(plan)  # Before Torch, CUDA, binary imports or output mutation.
    began = time.monotonic()
    # CUDA mappings are virtual address space. The queue owns the4GiB RSS
    # guard; an RLIMIT_AS would reject legitimate GPU mappings before kernels.
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Blind wall cap')))
    signal.alarm(175)
    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file
    import window_attention
    from transformers.models.gemma4.modeling_gemma4 import repeat_kv
    from e2b_compact_attention_cuda_resume_20261008 import load_library
    from e2b_compact_empirical_numerical_resume_20261008 import mapped
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability(0) != (8, 9):
        raise ValueError('Only the frozen SM89 operating domain is admitted')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    compact_module = load_library()
    softmax = load(plan['native_libraries']['e2b_window_softmax'], 'e2b_window_softmax')
    vjp = load(plan['native_libraries']['e2b_window_vjp'], 'e2b_window_vjp')
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'schema': 'e2b_compact_blind_dQ_resume_20261008_v1',
        'plan_sha256': sha(args.plan), 'source_sha256': plan['source_sha256'], 'cases': [],
        'automatic_promotion': False, 'original_strict_dQ_qualified': False,
        'numerically_qualified_by_this_worker': False, 'training_calls': 0,
        'kernel_timing_calls': 0, 'quality_calls': 0}
    for case in plan['cases']:
        cpu = load_file(str(Path(case['directory']) / 'local.safetensors'))
        metadata = json.loads((Path(case['directory']) / 'local.json').read_text())
        tokens = case['tokens']
        if metadata['sliding_window'] != 512 or cpu['query'].shape != (1, 8, tokens, 256):
            raise ValueError('Retained geometry differs')
        values = {}
        for name in ('query', 'key', 'value'):
            values[name] = torch.empty_strided(cpu[name].shape, metadata['strides'][name],
                                               dtype=cpu[name].dtype, device='cuda')
            values[name].copy_(cpu[name])
        query, key, value = (values[name] for name in ('query', 'key', 'value'))
        incoming, mask = cpu['upstream_gradient'].to('cuda'), cpu['mask'].to('cuda')
        if not all(x.dtype == torch.bfloat16 and bool(torch.isfinite(x).all())
                   for x in (query, key, value, incoming, mask)):
            raise ValueError('Nonfinite or non-BF16 fixture')
        # Original forward score/probability math only; AV is unnecessary for dQ.
        scores, unused_values, packed_mask, tail = window_attention.packed(query, key, value, mask, 577)
        probability32, unused_probability16 = softmax.forward(scores.contiguous(), packed_mask.contiguous(), tokens)
        del scores, unused_values, packed_mask, unused_probability16, mask
        dp = window_attention.packed_gradient(incoming.transpose(1, 2), value).contiguous()
        dense_ds, native_halo = vjp.backward_packed_halo(probability32, dp, tokens)
        del native_halo
        compact_ds = compact_module.compact_backward(probability32, dp, tokens)
        del probability32, dp, incoming, value, query, values
        operand = repeat_kv(key, 8)[0]
        old = mapped(case['proof']['path'])
        # Full-reduction represented-input identity is required before any reuse.
        old_weights = dense_ds[0, :, case['calibration_rows']].cpu().contiguous().view(torch.uint16).numpy()
        operand_bits = operand.cpu().contiguous().view(torch.uint16).numpy()
        old_full = load_file(case['proof']['path'])
        if not np.array_equal(old_weights, old_full['matrix16_selected'].view(torch.uint16).numpy()):
            raise ValueError('Original represented dS calibration rows differ')
        if not np.array_equal(operand_bits, old_full['operand16'].view(torch.uint16).numpy()):
            raise ValueError('Original represented dQ key differs')
        rows = case['blind_rows_prespecified']
        all_rows = rows + case['labeled_regression_rows']
        weights = dense_ds[0, :, all_rows].cpu().contiguous()
        matrix_bits = weights.view(torch.uint16).numpy()
        # Verify the NEW reference rows use exactly the candidate's compact
        # represented coefficients, including originalT implicit zero terms.
        represented = torch.zeros((8, len(all_rows), tokens), dtype=torch.bfloat16, device='cuda')
        for index, row in enumerate(all_rows):
            origin = max(0, (row // 64) * 64 - 576)
            length = min(640 + tokens % 64, tokens - origin)
            represented[:, index, origin:origin+length] = compact_ds[0, :, row // 64, row % 64, :length]
            columns = np.arange(tokens)
            if np.any(matrix_bits[:, index, (columns > row) | (row - columns >= 512)] & 0x7fff):
                raise ValueError('Reference coefficients escaped causal512')
        if not torch.equal(represented.cpu().contiguous().view(torch.uint16), weights.view(torch.uint16)):
            raise ValueError('New blind compact dS rows differ from represented reference')
        del represented
        # Only NEW rows receive exact contractions. AllT zeros remain in input.
        r64, s64, qbits, exact = exact_rows(matrix_bits[:, :16], operand_bits)
        native_full = dense_ds[0] @ operand
        candidate_full = compact_module.query_gradient(compact_ds, key, tokens)[0]
        native = native_full[:, all_rows].cpu().contiguous()
        candidate = candidate_full[:, all_rows].cpu().contiguous()
        if case['labeled_regression_rows']:
            old_index = case['calibration_rows'].index(500)
            r64 = np.concatenate((r64, old['reference64'][:, old_index:old_index+1]), axis=1)
            s64 = np.concatenate((s64, old['sum_absolute_products64'][:, old_index:old_index+1]), axis=1)
            from e2b_compact_empirical_numerical_resume_20261008 import direct_rne
            qbits = np.concatenate((qbits, direct_rne(old['reference64'][:, old_index:old_index+1])), axis=1)
        proof = args.output / f'T{tokens}-blind-dQ-proof.safetensors'
        proof_values = {'reference64': torch.from_numpy(r64), 'sum_absolute_products64': torch.from_numpy(s64),
            'correctly_rounded16': torch.from_numpy(qbits.copy()).view(torch.bfloat16),
            'native16': native, 'candidate16': candidate, 'matrix16_selected': weights,
            'operand16': torch.from_numpy(operand_bits.copy()).view(torch.bfloat16)}
        save_file(proof_values, str(proof))
        exact_file = args.output / f'T{tokens}-blind-exact-dyadic.json'
        exact_file.write_text(json.dumps({'lattice_binary_exponent': -266,
            'blind_rows': rows, 'exact_numerators': exact}, separators=(',', ':')) + '\n')
        arm_metrics = {arm: metrics(r64[:, :16], s64[:, :16], qbits[:, :16],
            tensor[:, :16].view(torch.uint16).numpy(), rows,
            case['original_assessed_global_RMS'], tokens)
            for arm, tensor in (('native', native), ('candidate', candidate))}
        regression = {arm: metrics(r64[:, 16:], s64[:, 16:], qbits[:, 16:],
            tensor[:, 16:].view(torch.uint16).numpy(), [500],
            case['original_assessed_global_RMS'], tokens)
            for arm, tensor in (('native', native), ('candidate', candidate))} if len(all_rows) > 16 else {}
        report['cases'].append({'tokens': tokens, 'blind_rows': rows,
            'labeled_regression_rows': case['labeled_regression_rows'],
            'full_T_represented_terms': tokens,
            'calibration_coefficient_rows_and_full_operand_bytes_unchanged': True,
            'blind_and_regression_compact_dS_fullT_row_bytes_equal_native': True,
            'proof': {'path': str(proof), 'sha256': sha(proof)},
            'exact_reference': {'path': str(exact_file), 'sha256': sha(exact_file),
                'method': 'Exact BF16 dyadic integer products, signed/absolute int64 exponent buckets, exact Python integer sums. Reference64/S64 are single binary64 roundings; BF16 rounding uses exact integer ties, never an FP32 intermediary.',
                'only_blind_rows_recomputed': True},
            'blind_metrics': arm_metrics, 'regression_metrics': regression,
            'peak_GPU_allocated_bytes': torch.cuda.max_memory_allocated()})
        del cpu, key, dense_ds, compact_ds, operand, native_full, candidate_full, old_full, old
        del weights, proof_values, native, candidate, exact, matrix_bits, operand_bits, old_weights
        torch.cuda.empty_cache()
        (args.output / 'blind-readout.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    report.update(status='BLIND_OPERATION_OUTPUTS_AND_EXACT_DYADIC_REFERENCES_RETAINED',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        elapsed_seconds=time.monotonic() - began,
        CPU_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        original_row_and_GQA_receipts_reused_unchanged=True)
    if report['elapsed_seconds'] >= 175 or report['CPU_peak_RSS_bytes'] > 4 * 2**30:
        raise ValueError('Blind worker exceeded resource budget')
    torch.cuda.synchronize()
    (args.output / 'blind-readout.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': report['status'], 'elapsed_seconds': report['elapsed_seconds'],
        'prospective_blind_policy_all_pass': all(a['prospective_blind_policy_pass']
            for c in report['cases'] for a in c['blind_metrics'].values()),
        'automatic_promotion': False}, allow_nan=False))


if __name__ == '__main__':
    main()
